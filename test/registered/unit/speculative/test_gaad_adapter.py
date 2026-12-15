"""Host-side handoff between linear model drafts and the GaaD planner."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from xgrammar import GrammarCompiler, GrammarMatcher, TokenizerInfo

from sglang.srt.speculative.gaad_adapter import (
    check_tp_verify,
    plan_draft_rows,
    plan_linear_drafts,
    read_model_drafts,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

EOS = 127
CPU = torch.device("cpu")


class TestLinearDrafts(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        compiler = GrammarCompiler(
            TokenizerInfo([bytes([i]) for i in range(256)], stop_token_ids=EOS),
            max_threads=1,
        )
        cls.ctx = compiler.compile_regex("[xy]cd[zw]")

    def test_mixed_batch(self):
        matcher = GrammarMatcher(self.ctx)
        drafts = torch.tensor(
            [list(row) for row in (b"xcez", b"xcdz", b"!cdz", b"abcd", b"ycdw")],
            dtype=torch.int32,
        )
        plan = plan_linear_drafts(
            draft_tokens=drafts,
            matchers=[
                matcher,
                GrammarMatcher(self.ctx),
                GrammarMatcher(self.ctx),
                None,
                GrammarMatcher(self.ctx),
            ],
            remaining_tokens=[9, 9, 9, 3, 1],
            vocab_size=256,
            width=9,
            topk=1,
            all_greedy=True,
        )
        self.assertEqual(
            [bytes(row.token_ids) for row in plan.rows],
            [b"xcd", b"xcdz", b"", b"ab", b""],
        )
        self.assertTrue(matcher.accept_token(ord("y")))
        self.assertEqual(plan.rows[0].from_grammar, (False, True, True))
        self.assertEqual(plan.rows[1].from_grammar, (False, True, True, False))
        self.assertFalse(any(plan.rows[3].from_grammar))
        staged = plan.stage(device=CPU, pad_token=255)
        self.assertEqual(staged.tokens.dtype, torch.int64)
        self.assertEqual(staged.valid_lens.dtype, torch.int32)
        self.assertEqual(staged.valid_lens.tolist(), [3, 4, 0, 2, 0])
        self.assertEqual(read_model_drafts(staged.tokens)[0], list(b"xcd") + [255] * 5)
        self.assertEqual(plan.count_grammar_accept([3, 5, 1, 3, 1]), 3)
        for lengths in ([3], [0, 1, 1, 1, 1], [4, 5, 2, 3, 1]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                plan.count_grammar_accept(lengths)
        for pad in (-1, 256):
            with self.subTest(pad=pad), self.assertRaises(ValueError):
                plan.stage(device=CPU, pad_token=pad)

    def test_extension_reserves_bonus(self):
        for width, remaining, expected in ((4, 8, b"xcd"), (9, 3, b"xc"), (2, 8, b"x")):
            with self.subTest(width=width):
                plan = plan_draft_rows(
                    model_drafts=[b"x"],
                    matchers=[GrammarMatcher(self.ctx)],
                    remaining_tokens=[remaining],
                    vocab_size=256,
                    width=width,
                )
                self.assertEqual(plan.rows[0].token_ids, tuple(expected))
                self.assertEqual(plan.count_grammar_accept([2]), 0)

    def test_tp2_rejects_divergent_candidates_and_accepts(self):
        from sglang.srt.sampling.verify_accept import TreeAccept

        tree = SimpleNamespace(
            draft_token=torch.tensor([1, 2, 0]),
            retrieve_next_token=torch.tensor([[1, -1, -1]]),
            retrieve_next_sibling=torch.tensor([[-1, -1, -1]]),
        )
        accept = TreeAccept(
            tokens=torch.tensor([2, 3, 0]),
            accept_index=torch.tensor([[0, 1, -1]]),
            accept_lens=torch.tensor([2]),
        )
        reference = []

        def gather(local, dim):
            if not reference:
                reference.append(local.clone())
            return torch.cat([reference[0], local], dim=dim)

        group = SimpleNamespace(all_gather=gather)
        check_tp_verify(tree, accept, group)
        accept.tokens[2] = 42  # Outside the live path.
        accept.accept_index[0, 2] = 999  # Never gather unused slots.
        check_tp_verify(tree, accept, group)
        for tensor in (
            tree.draft_token,
            tree.retrieve_next_token,
            tree.retrieve_next_sibling,
            accept.tokens,
            accept.accept_lens,
        ):
            tensor.view(-1)[0] -= 1
            with self.assertRaisesRegex(RuntimeError, "TP2"):
                check_tp_verify(tree, accept, group)
            tensor.view(-1)[0] += 1
        # Even two identical malformed decisions must fail without an
        # out-of-bounds device gather before the collective.
        accept.accept_index[0, 1] = 999
        reference.clear()
        with self.assertRaisesRegex(RuntimeError, "batch row 0"):
            check_tp_verify(tree, accept, group)
        self.assertEqual(len(reference), 1)

    def test_bypass_before_copy(self):
        matcher = GrammarMatcher(self.ctx)
        with patch("sglang.srt.speculative.gaad_adapter.async_d2h") as copy:
            for topk, greedy, grammar in (
                (2, True, matcher),
                (1, False, matcher),
                (1, True, None),
            ):
                self.assertIsNone(
                    plan_linear_drafts(
                        draft_tokens=torch.tensor([[1]]),
                        matchers=[grammar],
                        remaining_tokens=[9],
                        vocab_size=256,
                        width=4,
                        topk=topk,
                        all_greedy=greedy,
                    )
                )
            copy.assert_not_called()

    def test_invalid_inputs(self):
        for tensor in (torch.zeros(1, 1), torch.tensor([42])):
            with self.assertRaises(ValueError):
                read_model_drafts(tensor)
        done = GrammarMatcher(self.ctx)
        for token in [*b"xcdz", EOS]:
            self.assertTrue(done.accept_token(token))
        args = dict(
            model_drafts=[b"x"],
            matchers=[None],
            remaining_tokens=[3],
            width=4,
            vocab_size=256,
        )
        for changes in (
            dict(model_drafts=[]),
            dict(model_drafts=[b"abcd"]),
            dict(model_drafts=[[-1]]),
            dict(matchers=[done]),
            dict(matchers=[]),
            dict(remaining_tokens=[0]),
            dict(remaining_tokens=[3, 3]),
            dict(width=1),
            dict(vocab_size=0),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                plan_draft_rows(**(args | changes))


if __name__ == "__main__":
    unittest.main()
