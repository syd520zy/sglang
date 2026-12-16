"""Exercise the linear verifier with fixed candidate rows, without loading a model."""

import os
import unittest
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import xgrammar as xgr

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.srt.constrained.base_grammar_backend import GrammarMask
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammar
from sglang.srt.sampling.grammar_mask import build_verify_grammar_mask
from sglang.srt.speculative.gaad_adapter import (
    merge_block_drafts,
)
from sglang.srt.speculative.gaad_tp import check_tp_block_verify
from sglang.srt.utils.device import is_npu
from sglang.test.test_utils import CustomTestCase

ROOT, WRONG, EOS = 1, 2, 255
# Exercise both sides of packed int32 mask boundaries.
LETTERS = [31, 32, 0, 63, 64, 95, 96, 127, 128]
VOCAB_SIZE = 256


def make_grammar(ctx):
    grammar = XGrammarGrammar(
        matcher=xgr.GrammarMatcher(ctx, max_rollback_tokens=len(LETTERS)),
        vocab_size=VOCAB_SIZE,
        ctx=ctx,
        override_stop_tokens=[EOS],
    )
    grammar.accept_token(ROOT)
    return grammar


class TestGrammarVerify(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        npu = is_npu()
        cls.device = torch.device(
            "npu" if npu else "cuda", int(os.environ.get("LOCAL_RANK", "0"))
        )
        torch.get_device_module(cls.device).set_device(cls.device)
        cls.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if cls.world_size not in (1, 2):
            raise ValueError("Use one device or a two-rank torchrun job")
        if cls.world_size == 2:
            dist.init_process_group(
                "hccl" if npu else "nccl", timeout=timedelta(seconds=120)
            )
            cls.addClassCleanup(dist.destroy_process_group)

        vocab = [f"unused{i}" for i in range(VOCAB_SIZE)]
        vocab[ROOT] = "@"
        for token, letter in zip(LETTERS, "abcdefghi", strict=True):
            vocab[token] = letter
        compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(vocab, stop_token_ids=[EOS]))
        cls.full = compiler.compile_regex("@abcdefghi")
        cls.early = compiler.compile_regex("@ab")

    def test_block_cutoff_selects_bonus_before_matching_zero_padding(self):
        from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptGreedy

        batch = SimpleNamespace(
            reqs=[
                SimpleNamespace(
                    output_ids=[ROOT], sampling_params=SimpleNamespace(max_new_tokens=n)
                )
                for n in (2, 4, 20)
            ],
            sampling_info=SimpleNamespace(
                facts=SimpleNamespace(all_greedy=True),
                grammars=[make_grammar(self.full) for _ in range(3)],
                vocab_size=VOCAB_SIZE,
            ),
        )
        for width in (16,):
            tokens = torch.full((3, width), WRONG, device=self.device)
            tokens[:, 0] = ROOT
            merged, cutoff, tree = merge_block_drafts(batch, tokens)
            self.assertEqual(cutoff[:2].tolist(), [1, 3])
            child, _, host = tree.resolve()
            self.assertEqual(child[0, 0].item(), -1)
            self.assertEqual(child[1, 2].item(), -1)
            self.assertTrue(torch.equal(merged.cpu(), host))
            # Match every padding ID. The last prediction must never leak
            # into a shorter row or increment the committed prefix.
            predict = merged.roll(-1, dims=1)
            predict[:, -1] = WRONG
            correct, bonus, _ = AcceptGreedy.execute(
                candidates=merged,
                target_predict=predict,
                target_logits=None,
                verify_num_draft_tokens=width,
                cutoff_verify_lens=cutoff,
            )
            self.assertEqual(correct.tolist(), (cutoff - 1).tolist())
            self.assertEqual(bonus[:2].tolist(), [0, 0])
            mask = build_verify_grammar_mask(
                grammars=batch.sampling_info.grammars,
                tree=tree,
                vocab_size=VOCAB_SIZE,
                device=self.device,
            )
            self.check_ranks("block mask", mask.vocab_mask)
            logits = torch.zeros(3 * width, VOCAB_SIZE, device=self.device)
            logits[:, WRONG] = 10
            mask.apply(logits)
            correct, bonus, _ = AcceptGreedy.execute(
                candidates=merged,
                target_logits=logits,
                verify_num_draft_tokens=width,
                cutoff_verify_lens=cutoff,
            )
            self.assertEqual(correct[:2].tolist(), [0, 2])
            self.assertEqual(bonus[:2].tolist(), [LETTERS[0], LETTERS[2]])
            if self.world_size == 2:
                group = SimpleNamespace(world_size=2, all_gather=self.gather)
                check_tp_block_verify(merged, cutoff, correct, bonus, group)
                changed = bonus.clone()
                if dist.get_rank() == 1:
                    changed[1] += 1
                with self.assertRaisesRegex(RuntimeError, "batch row 1"):
                    check_tp_block_verify(merged, cutoff, correct, changed, group)

    @staticmethod
    def gather(local, dim):
        peers = [torch.empty_like(local) for _ in range(2)]
        dist.all_gather(peers, local)
        return torch.cat(peers, dim=dim)

    def test_masked_greedy_tie(self):
        """A precision tie must pick the lower legal ID even across vocab tiles."""
        # Candidate IDs from the Qwen3.5 BF16 divergence on request 9.
        low, high = 1948, 98817
        vocab_size = 131072
        packed = torch.zeros(3, vocab_size // 32, dtype=torch.int32)
        for token in (low, high):
            packed[:, token // 32] |= 1 << (token % 32)
        mask = GrammarMask(make_grammar(self.full), packed.to(self.device))
        logits = torch.full((3, vocab_size), -10.0, device=self.device)
        logits[:, WRONG] = 10
        logits[:, low] = 1
        logits[:, high] = torch.tensor([1.125, 1.0, 0.875], device=self.device)
        mask.apply(logits)
        target = sampling_argmax(logits)
        self.check_ranks("tie and near-tie", target)
        self.assertEqual(target.tolist(), [high, low, low])

    def check_ranks(self, name, tensor):
        if self.world_size == 2:
            packet = tensor.to(device=self.device, dtype=torch.int32).contiguous()
            peers = [torch.empty_like(packet) for _ in range(2)]
            dist.all_gather(peers, packet)
            torch.testing.assert_close(peers[0].cpu(), peers[1].cpu(), msg=name)


if __name__ == "__main__":
    unittest.main()
