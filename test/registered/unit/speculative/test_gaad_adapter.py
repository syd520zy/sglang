"""CPU tests for Combined GaaD with real XGrammar matchers and verify trees."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import xgrammar as xg

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammar
from sglang.srt.speculative.gaad_adapter import (
    can_plan_model_batch,
    merge_block_drafts,
    plan_model_batch,
)
from sglang.srt.speculative.gaad_planner import GrammarDraft

CPU = torch.device("cpu")
EOS = 127
VOCAB = [bytes([i]) for i in range(256)] + [b"ab"]
AB = 256


class _Request:
    def __init__(self):
        self.sampling_params = NS(max_new_tokens=10)
        self.output_ids = [ord("z")]
        self.inflight_steps = 1


def batch_for(*grammars):
    return NS(
        reqs=[_Request() for _ in grammars],
        sampling_info=NS(
            grammars=grammars, facts=NS(all_greedy=True), vocab_size=len(VOCAB)
        ),
    )


class TestCombinedGaaD(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = xg.GrammarCompiler(
            xg.TokenizerInfo(VOCAB, stop_token_ids=EOS), max_threads=1
        )

    def grammar(self, regex="z[xy]cd[uw]"):
        ctx = self.compiler.compile_regex(regex)
        g = XGrammarGrammar(xg.GrammarMatcher(ctx), len(VOCAB), ctx, EOS)
        g.accept_token(ord("z"))
        return g

    @unittest.skipUnless(
        hasattr(xg.GrammarMatcher, "find_jump_forward_tokens"), "requires token jumps"
    )
    def test_mixed_model_prefix_and_target_only_suffix(self):
        grammar = self.grammar("zabc[xy]")
        batch = batch_for(
            grammar, self.grammar("zabc[xy]"), self.grammar(), None, BaseGrammarObject()
        )
        batch.reqs[3].sampling_params.max_new_tokens = 4
        ids = torch.tensor([list(s) for s in (b"abc", b"!bc", b"!cd", b"xyz", b"def")])
        plan = plan_model_batch(batch, ids, topk=1, width=4)
        self.assertEqual(
            plan.rows,
            (
                GrammarDraft(tuple(b"abc"), 3),
                GrammarDraft((AB, ord("c")), 0),
                GrammarDraft((), 0),
                GrammarDraft(tuple(b"xy"), 2),
                GrammarDraft(tuple(b"def"), 3),
            ),
        )
        self.assertEqual(grammar.accepted_tokens, [ord("z")])
        self.assertTrue(grammar.matcher.accept_token(AB))
        self.assertEqual(ids[1].tolist(), list(b"!bc"))

    @unittest.skipUnless(
        hasattr(xg.GrammarMatcher, "find_jump_forward_tokens"), "requires token jumps"
    )
    def test_grow_a_short_model_draft_within_both_limits(self):
        batch = batch_for(self.grammar(), self.grammar())
        batch.reqs[0].sampling_params.max_new_tokens = 4
        plan = plan_model_batch(
            batch, torch.tensor([[ord("x")], [ord("y")]]), topk=1, width=4
        )
        self.assertEqual(
            plan.rows,
            (GrammarDraft(tuple(b"xc"), 1), GrammarDraft(tuple(b"ycd"), 1)),
        )

    def test_pending_budget_follows_request_after_reordering(self):
        batch = batch_for(None, self.grammar(), self.grammar())
        plain, short, last = batch.reqs
        for req in batch.reqs:
            req.sampling_params.max_new_tokens = 5
            req.inflight_steps = 2
        pending = {last: [1, 2, 3], plain: [1], short: [1, 2]}
        ids = torch.tensor([list(b"xcd")] * 3)
        plan = plan_model_batch(batch, ids, topk=1, width=4, pending=pending)
        self.assertEqual([r.tokens for r in plan.rows], [tuple(b"xc"), (ord("x"),), ()])
        self.assertIsNone(plan.host_tree(batch))
        self.assertIsNone(plan_model_batch(batch, ids, topk=1, width=4))
        pending[last].append(4)
        exhausted = plan_model_batch(batch, ids, topk=1, width=4, pending=pending)
        self.assertEqual(exhausted.rows, plan.rows)

    def test_unresolved_and_exhausted_rows_do_not_disable_the_batch(self):
        batch = batch_for(self.grammar(), None, self.grammar(), self.grammar())
        unresolved, _, ready, exhausted = batch.reqs
        unresolved.inflight_steps = ready.inflight_steps = 2
        exhausted.sampling_params.max_new_tokens = len(exhausted.output_ids)
        ids = torch.tensor([list(b"zxcd")] * 4, dtype=torch.int32)
        merged, cutoff, tree = merge_block_drafts(batch, ids, pending={ready: [1]})
        self.assertEqual(cutoff.tolist(), [1, 4, 4, 1])
        self.assertEqual(merged[:, 0].tolist(), [ord("z")] * 4)
        self.assertEqual(
            merged[:, 1:].tolist(), [[0] * 3, list(b"xcd"), list(b"xcd"), [0] * 3]
        )
        children, _, _ = tree.resolve()
        self.assertEqual(children[[0, 3]].tolist(), [[-1] * 4] * 2)

    def test_invalid_ids_truncate_only_the_dependent_model_suffix(self):
        batch = batch_for(self.grammar(), None, BaseGrammarObject(), None)
        ids = torch.tensor(
            [
                list(b"xcd"),
                [1, -1, 2],
                [len(VOCAB), 3, 4],
                [0, AB, len(VOCAB)],
            ]
        )
        plan = plan_model_batch(batch, ids, topk=1, width=4)
        self.assertEqual(
            plan.rows,
            (
                GrammarDraft(tuple(b"xcd"), 3),
                GrammarDraft((1,), 1),
                GrammarDraft((), 0),
                GrammarDraft((0, AB), 2),
            ),
        )

    @unittest.skipUnless(
        hasattr(xg.GrammarMatcher, "find_jump_forward_tokens"), "requires token jumps"
    )
    def test_invalid_model_id_allows_a_target_only_jump(self):
        batch = batch_for(self.grammar("zabc[xy]"))
        ids = torch.tensor([[len(VOCAB), ord("c"), ord("x")]])
        plan = plan_model_batch(batch, ids, topk=1, width=4)
        self.assertEqual(plan.rows, (GrammarDraft((AB, ord("c")), 0),))

    def test_preflight_does_not_cache_grammar_state(self):
        grammar = self.grammar()
        batch = batch_for(None, grammar)
        self.assertFalse(can_plan_model_batch(batch, topk=2))
        batch.sampling_info.facts.all_greedy = False
        self.assertFalse(can_plan_model_batch(batch))
        batch.sampling_info.facts.all_greedy = True
        self.assertTrue(can_plan_model_batch(batch))
        # A barrier can finish the last active grammar after preflight.
        grammar.finished = True
        self.assertFalse(can_plan_model_batch(batch))
        self.assertIsNone(
            plan_model_batch(batch, torch.tensor([[1], [2]]), topk=1, width=2)
        )
        batch.sampling_info = None
        self.assertFalse(can_plan_model_batch(batch))

    def test_padding_never_extends_the_verify_chain(self):
        batch = batch_for(self.grammar(), self.grammar(), None)
        batch.reqs[1].sampling_params.max_new_tokens = 3
        ids = torch.tensor(
            [list(b"!cd"), list(b"ycd"), list(b"xcd")], dtype=torch.int32
        )
        plan = plan_model_batch(batch, ids, topk=1, width=4)
        staged = plan.stage(device=CPU, pad_token=ord("x"))
        self.assertEqual(staged.valid_lens.dtype, torch.int32)
        self.assertEqual(staged.valid_lens.tolist(), [0, 1, 3])
        self.assertEqual(staged.tokens.dtype, torch.int64)
        self.assertEqual(
            staged.tokens.tolist(), [list(b"xxx"), list(b"yxx"), list(b"xcd")]
        )
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                packed = plan.stage(device=CPU, dtype=dtype, pad_token=ord("x"))
                self.assertEqual(packed.tokens.dtype, dtype)
                self.assertEqual(packed.valid_lens.dtype, torch.int32)
                self.assertEqual(packed.tokens.tolist(), staged.tokens.tolist())
                self.assertEqual(packed.valid_lens.tolist(), [0, 1, 3])
                self.assertEqual(
                    packed.tokens.untyped_storage().data_ptr(),
                    packed.valid_lens.untyped_storage().data_ptr(),
                )
        with self.assertRaises(ValueError):
            plan.stage(device=CPU, dtype=torch.float32)
        links = torch.arange(1, 5).repeat(3, 1)
        staged.limit_children(links)
        self.assertEqual(links.tolist(), [[-1] * 4, [1, -1, -1, -1], [1, 2, 3, -1]])
        tree = plan.host_tree(batch)
        children, siblings, tokens = tree.resolve()
        self.assertTrue(torch.equal(children, links))
        self.assertTrue((siblings == -1).all())
        self.assertEqual(tokens[:, 0].tolist(), [ord("z")] * 3)
        self.assertEqual(
            tree.uncommitted_output_ids([[], [], []])[4:8], [[], [ord("y")], [], []]
        )
        with self.assertRaises(ValueError):
            plan.stage(device=CPU, pad_token=len(VOCAB))

    def test_block_cutoff_includes_device_root(self):
        batch = batch_for(self.grammar(), None)
        ids = torch.tensor([[42, 1, 2], [43, 3, 4]], dtype=torch.int32)
        merged, cutoff, tree = merge_block_drafts(batch, ids)
        self.assertEqual(merged.tolist(), [[42, 0, 0], [43, 3, 4]])
        self.assertEqual(merged.dtype, ids.dtype)
        self.assertEqual(cutoff.tolist(), [1, 3])
        children, _, host = tree.resolve()
        self.assertTrue(torch.equal(host, merged))
        self.assertEqual(children.tolist(), [[-1] * 3, [1, 2, -1]])
        self.assertEqual(ids[0].tolist(), [42, 1, 2])

    def test_unsupported_batches_bypass_the_host_copy(self):
        batch = batch_for(self.grammar())
        ids = torch.tensor([[42, 1, 2]])
        with patch(
            "sglang.srt.speculative.gaad_adapter.async_d2h",
            side_effect=AssertionError("unexpected host transfer"),
        ):
            self.assertIsNone(plan_model_batch(batch, ids, topk=2, width=4))
            batch.sampling_info.facts.all_greedy = False
            self.assertIsNone(plan_model_batch(batch, ids, topk=1, width=4))
            blocked = batch_for(self.grammar(), None)
            blocked.reqs[0].inflight_steps = 2
            self.assertIsNone(
                plan_model_batch(blocked, ids.repeat(2, 1), topk=1, width=4)
            )
            original, cutoff, tree = merge_block_drafts(
                batch_for(None, BaseGrammarObject()), ids.repeat(2, 1)
            )
            self.assertEqual(original.tolist(), ids.repeat(2, 1).tolist())
            self.assertIsNone(cutoff)
            self.assertIsNone(tree)

    def test_invalid_inputs(self):
        batch = batch_for(self.grammar(), None)
        for ids in (
            torch.zeros(2, 1),
            torch.tensor([1, 2]),
            torch.tensor([[1]]),
            torch.tensor([[1, 2, 3, 4]] * 2),
        ):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                plan_model_batch(batch, ids, topk=1, width=4)

    def test_mtp_overlap_counts_pending_tokens_before_building_tree(self):
        from sglang.srt.speculative import eagle_worker_common as eagle

        batch = batch_for(self.grammar())
        batch.has_grammar = True
        batch.forward_mode = NS(is_idle=lambda: False)
        batch.seq_lens = torch.tensor([1])
        batch.seq_lens_sum = 1
        req = batch.reqs[0]
        req.inflight_steps = 2
        req.sampling_params.max_new_tokens = 5

        barrier_calls = []

        def barrier(*, include_grammar):
            barrier_calls.append(include_grammar)
            return {req: [10, 11]}

        # Replace only the CUDA tree builder with a full linear chain.
        def chain(roots, parents, scores, drafts, *args, **kwargs):
            self.assertEqual(drafts.dtype, torch.int32)
            return (
                torch.ones(4, dtype=torch.bool),
                torch.arange(4),
                torch.arange(4).view(1, 4),
                torch.tensor([[1, 2, 3, -1]]),
                torch.full((1, 4), -1),
                torch.cat((roots[:, None], drafts), dim=1).flatten(),
            )

        worker = NS(
            sampling_barrier=barrier,
            model_runner=NS(attn_backend=NS(verify_mask=None)),
        )
        with patch.object(eagle, "build_tree_kernel_efficient", chain):
            for enabled, supported in ((False, True), (True, True), (True, False)):
                with self.subTest(enabled=enabled, supported=supported):
                    expect_plan = enabled and supported
                    barrier_calls.clear()
                    batch.sampling_info.grammars = (
                        self.grammar() if supported else BaseGrammarObject(),
                    )
                    verify = eagle.build_eagle_verify_input(
                        batch=batch,
                        draft_input=NS(bonus_tokens=torch.tensor([ord("z")])),
                        parent_list=torch.tensor([[0, 1]]),
                        top_scores_index=torch.arange(3).view(1, 3),
                        draft_tokens=torch.tensor([list(b"xcd")], dtype=torch.int32),
                        draft_probs=None,
                        target_worker=worker,
                        topk=1,
                        num_steps=3,
                        num_draft_tokens=4,
                        tree_mask_mode=eagle.TreeMaskMode.FULL_MASK,
                        device="cpu",
                        use_gaad=enabled,
                    )
                    self.assertEqual(barrier_calls, [True] if expect_plan else [])
                    self.assertEqual(
                        verify.draft_token.tolist(),
                        [ord("z"), ord("x"), 0, 0] if expect_plan else list(b"zxcd"),
                    )
                    self.assertEqual(
                        verify.retrieve_next_token.tolist(),
                        [[1, -1, -1, -1]] if expect_plan else [[1, 2, 3, -1]],
                    )
                    self.assertIsNone(verify.host_tree)

    def test_dflash_greedy_does_not_accept_matching_padding(self):
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        batch = batch_for(self.grammar(), self.grammar())
        first, second = batch.reqs
        for req in batch.reqs:
            req.inflight_steps = 2
            req.sampling_params.max_new_tokens = 5
        merged, cutoff, _ = merge_block_drafts(
            batch,
            torch.tensor([list(b"zxcd")] * 2),
            pending={second: [ord("z")], first: [10, 11, ord("z")]},
        )
        # Predict every padded token correctly. The unbounded path would accept all three.
        predictions = merged.roll(-1, 1).reshape(-1, 1)
        logits = torch.zeros(8, len(VOCAB)).scatter_(1, predictions, 1.0)
        worker = NS(
            _selector_sample=None,
            _use_triton_accept_bonus=False,
            block_size=4,
            _tp_sync=NS(sync=lambda *args: None),
        )
        result = DFlashWorkerV2._accept_block(
            worker,
            candidates=merged,
            next_token_logits=logits,
            sampling_info=batch.sampling_info,
            draft_input=None,
            prefix_lens=torch.tensor([1, 1]),
            bs=2,
            cutoff_verify_lens=cutoff,
        )
        self.assertEqual(result.accept_lens.tolist(), [1, 3])
        self.assertEqual(result.new_seq_lens.tolist(), [2, 4])
        self.assertEqual(result.bonus_tokens.tolist(), [0, 0])

    def test_dspark_greedy_does_not_accept_matching_padding(self):
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            accept_draft_tokens,
        )

        batch = batch_for(self.grammar(), self.grammar())
        first, second = batch.reqs
        for req in batch.reqs:
            req.inflight_steps = 2
            req.sampling_params.max_new_tokens = 5
        merged, cutoff, _ = merge_block_drafts(
            batch,
            torch.tensor([list(b"zxcd")] * 2),
            pending={second: [ord("z")], first: [10, 11, ord("z")]},
        )
        # Predict every padded token correctly. The unbounded path would accept all three.
        predictions = merged.roll(-1, 1).reshape(-1, 1)
        logits = torch.zeros(8, len(VOCAB)).scatter_(1, predictions, 1.0)
        correct, bonus, trimmed = accept_draft_tokens(
            candidates=merged,
            target_logits=logits,
            draft_block=NS(greedy_mask=None),
            sampling_info=batch.sampling_info,
            draft_input=None,
            gamma=3,
            verify_num_draft_tokens=4,
            cutoff_verify_lens=cutoff,
        )
        self.assertEqual(correct.tolist(), [0, 2])
        self.assertEqual(bonus.tolist(), [0, 0])
        self.assertEqual(trimmed.tolist(), [3, 1])


if __name__ == "__main__":
    unittest.main()
