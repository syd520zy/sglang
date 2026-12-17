"""Cross-rank agreement and verification bounds for Ascend GaaD."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.speculative.gaad_tp import check_tp_block_verify, check_tp_verify
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestGrammarTP(CustomTestCase):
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
        # Both ranks agree on the padding token, but the live chain ended.
        tree.retrieve_next_token[0, 0] = -1
        reference.clear()
        with self.assertRaisesRegex(RuntimeError, "batch row 0"):
            check_tp_verify(tree, accept, group)
        tree.retrieve_next_token[0, 0] = 1
        # Even two identical malformed decisions must fail without an
        # out-of-bounds device gather before the collective.
        accept.accept_index[0, 1] = 999
        reference.clear()
        with self.assertRaisesRegex(RuntimeError, "batch row 0"):
            check_tp_verify(tree, accept, group)
        self.assertEqual(len(reference), 1)

    def test_tp2_block_cutoff_includes_root_and_reserves_bonus(self):
        for width in (8, 16):
            candidates = torch.arange(2 * width).view(2, width)
            cutoff = torch.tensor([1, width], dtype=torch.int32)
            correct = cutoff - 1
            bonus = torch.tensor([0, 99])
            group = SimpleNamespace(
                world_size=2, all_gather=lambda local, dim: local.repeat(2, 1)
            )
            check_tp_block_verify(candidates, None, correct, bonus, group)
            check_tp_block_verify(candidates, cutoff, correct, bonus, group)
            for lens, count in (
                (0, 0),
                (1, 1),
                (width, width),
                (width + 1, 0),
                (1, -1),
            ):
                with (
                    self.subTest(width=width, lens=lens, count=count),
                    self.assertRaisesRegex(RuntimeError, "batch row 1"),
                ):
                    check_tp_block_verify(
                        candidates,
                        torch.tensor([1, lens]),
                        torch.tensor([0, count]),
                        bonus,
                        group,
                    )

            for column in (0, width - 1, width, width + 1, width + 2):

                def disagree(local, dim, column=column):
                    peer = local.clone()
                    peer[1, column] += 1
                    return torch.cat((local, peer), dim=dim)

                group.all_gather = disagree
                with self.assertRaisesRegex(RuntimeError, "batch row 1"):
                    check_tp_block_verify(candidates, cutoff, correct, bonus, group)


if __name__ == "__main__":
    unittest.main()
