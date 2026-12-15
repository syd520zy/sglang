"""Exercise the linear verifier with fixed candidate rows, without loading a model."""

import os
import unittest
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import xgrammar as xgr

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.speculative.eagle import (
    build_chain_tree,
    chain_accept,
    fill_bonus_tokens_func,
    prepare_verify_commit_outputs,
)
from sglang.kernels.ops.speculative.spec_tree import (
    TreeMaskMode,
    verify_tree_greedy_func,
)
from sglang.srt.constrained.base_grammar_backend import GrammarMask
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammar
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.grammar_mask import build_verify_grammar_mask
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.verify_accept import TreeAccept
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.eagle_utils import (
    _verify_outputs,
    build_tree_kernel_efficient,
)
from sglang.srt.speculative.eagle_worker_common import build_eagle_verify_input
from sglang.srt.speculative.gaad_adapter import (
    check_tp_verify,
    merge_block_drafts,
    plan_model_batch,
)
from sglang.srt.utils.device import async_h2d, is_npu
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

    def test_linear_verify(self):
        for width in (4, 9):
            with self.subTest(width=width):
                self.check_width(width)

    def test_block_cutoff_selects_bonus_before_matching_zero_padding(self):
        if self.device.type != "cuda":
            self.skipTest("Static DFlash and DSpark drafts require CUDA")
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
        for width in (8, 16):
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

    def test_planner_to_greedy_verify(self):
        """Matching padding must neither advance the grammar nor count as a draft."""
        for width in (4, 9):
            with self.subTest(width=width):
                self.check_planner(width)

    def check_planner(self, width):
        device = self.device
        grammars = [make_grammar(self.full) for _ in range(3)]
        depth = width - 1
        model = [[LETTERS[0]] + [WRONG] * (depth - 1)] * 3 + [LETTERS[:depth]]
        draft = async_h2d(model, dtype=torch.int64, device=device)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            has_grammar=True,
            reqs=[
                SimpleNamespace(
                    output_ids=[ROOT],
                    inflight_steps=1,
                    sampling_params=SimpleNamespace(max_new_tokens=n),
                )
                for n in (17, 4, 2, 5)
            ],
            sampling_info=SimpleNamespace(
                facts=SimpleNamespace(all_greedy=True),
                grammars=grammars + [None],
                vocab_size=VOCAB_SIZE,
            ),
            seq_lens=torch.tensor([1, 15, 16, 127], device=device),
            seq_lens_sum=159,
        )
        plan = plan_model_batch(batch, draft, topk=1, width=width)
        staged = plan.stage(device=device)
        self.check_ranks("planner candidates", staged.tokens)
        self.check_ranks("planner lengths", staged.valid_lens)
        self.assertEqual(staged.valid_lens.tolist(), [depth, 2, 0, 3])
        runner = SimpleNamespace(attn_backend=SimpleNamespace(verify_mask=None))
        columns = torch.arange(depth, device=device).repeat(4, 1)
        kwargs = dict(
            batch=batch,
            draft_input=EagleDraftInput(
                bonus_tokens=torch.full((4,), ROOT, device=device)
            ),
            parent_list=columns - 1,
            top_scores_index=columns,
            draft_tokens=draft,
            draft_probs=None,
            target_worker=SimpleNamespace(model_runner=runner),
            topk=1,
            num_steps=depth,
            num_draft_tokens=width,
            tree_mask_mode=TreeMaskMode.FULL_MASK,
            device=str(device),
        )
        original = build_eagle_verify_input(**kwargs)
        torch.testing.assert_close(original.draft_token.view(4, width)[:, 1:], draft)
        verify = build_eagle_verify_input(**kwargs, use_gaad=True)
        self.assertEqual(verify.max_tree_depth, width)
        candidates = verify.draft_token.view(4, width)
        torch.testing.assert_close(candidates[:, 1:], staged.tokens)
        self.assertEqual(candidates[1, 3].item(), LETTERS[2])
        tree = HostVerifyTree.from_device(
            verify.retrieve_next_token, verify.retrieve_next_sibling, candidates
        )
        self.assertIsNone(original.host_tree)
        self.assertIsNotNone(verify.host_tree)
        for host, copied in zip(
            verify.host_tree.resolve(), tree.resolve(), strict=True
        ):
            torch.testing.assert_close(host, copied)
        mask = build_verify_grammar_mask(
            grammars=grammars + [None], tree=tree, vocab_size=VOCAB_SIZE, device=device
        )
        self.check_ranks("planner mask", mask.vocab_mask)
        logits = torch.zeros(4 * width, VOCAB_SIZE, device=device)
        logits[:, WRONG] = 10
        mask.apply(logits)
        target = sampling_argmax(logits).view(4, width)
        self.check_ranks("planner target", target)
        predict, slots, counts, _ = _verify_outputs(
            rows=4 * width, bs=4, depth=width, device=device, packed=False
        )
        verify_tree_greedy_func(
            predicts=predict,
            accept_index=slots,
            accept_token_num=counts,
            candidates=candidates,
            retrieve_index=verify.retrieve_index,
            retrieve_next_token=verify.retrieve_next_token,
            retrieve_next_sibling=verify.retrieve_next_sibling,
            target_predict=target,
        )
        expected = [LETTERS[:width], LETTERS[:3], LETTERS[:1], [WRONG]]
        self.check_results(counts, slots, predict, expected)
        self.assertEqual(plan.count_grammar_accept((counts + 1).tolist()), width + 1)
        if self.world_size == 2:
            # torchrun initializes a process group, not a full serving runtime.
            def gather(local, dim):
                peers = [torch.empty_like(local) for _ in range(2)]
                dist.all_gather(peers, local)
                return torch.cat(peers, dim=dim)

            group = SimpleNamespace(all_gather=gather)
            accept = TreeAccept(
                tokens=predict, accept_index=slots, accept_lens=counts + 1
            )
            check_tp_verify(verify, accept, group)
            # Both ranks must detect a local decision mismatch without
            # overwriting the other rank's prediction.
            changed = predict.clone()
            if dist.get_rank() == 1:
                changed[0] += 1
            bad = TreeAccept(tokens=changed, accept_index=slots, accept_lens=counts + 1)
            with self.assertRaisesRegex(RuntimeError, "TP2"):
                check_tp_verify(verify, bad, group)
            # A broken kernel may produce the same out-of-range index on
            # both ranks. Check the layout without ever indexing that slot.
            invalid = slots.clone()
            invalid[1, 0] = predict.numel()
            bad = TreeAccept(
                tokens=predict, accept_index=invalid, accept_lens=counts + 1
            )
            with self.assertRaisesRegex(RuntimeError, "batch row 1"):
                check_tp_verify(verify, bad, group)
        for grammar in grammars:
            self.assertEqual(grammar.accepted_tokens, [ROOT])
        if device.type == "cuda":
            lens, slots = chain_accept(
                predict=predict,
                accept_index=slots,
                num_correct_drafts=counts,
                candidates=candidates,
                retrieve_index=verify.retrieve_index,
                retrieve_next_token=verify.retrieve_next_token,
                retrieve_next_sibling=verify.retrieve_next_sibling,
                target_predict=target,
                bonus_target=target,
                simulated_acc_len=None,
                real_draft_tokens=False,
                verify=True,
                finish=True,
            )
            self.check_results(counts, slots, predict, expected)
            torch.testing.assert_close(lens, counts + 1)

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

    def check_width(self, width):
        depth = width - 1
        # Full match, first/middle miss, short/empty, early EOS and a plain row.
        valid = [depth, depth, depth, 2, 0, depth, depth]
        expected = [
            LETTERS[:width],
            LETTERS[:1],
            LETTERS[:3],
            LETTERS[:3],
            LETTERS[:1],
            [*LETTERS[:2], EOS],
            [WRONG],
        ]
        lengths = [1, 15, 16, 17, 127, 128, 129]
        batch = len(lengths)
        drafts = [LETTERS[:depth] for _ in lengths]
        drafts[1][0] = WRONG
        drafts[2][2] = WRONG
        seq_lens = torch.tensor(lengths, device=self.device)
        tree_mask, positions, indices, child, sibling, tokens = (
            build_tree_kernel_efficient(
                bonus_tokens=torch.full((batch,), ROOT, device=self.device),
                parent_list=torch.arange(-1, depth - 1, device=self.device).repeat(
                    batch, 1
                ),
                top_scores_index=torch.arange(depth, device=self.device).repeat(
                    batch, 1
                ),
                draft_tokens=async_h2d(drafts, dtype=torch.long, device=self.device),
                seq_lens=seq_lens,
                seq_lens_sum=sum(lengths),
                topk=1,
                spec_steps=depth,
                num_verify_tokens=width,
            )
        )
        rows = tokens.view(batch, width)
        tree = HostVerifyTree.from_device(child, sibling, rows)
        reqs = [SimpleNamespace(grammar=make_grammar(self.full)) for _ in range(5)]
        reqs.extend(
            [
                SimpleNamespace(grammar=make_grammar(self.early)),
                SimpleNamespace(grammar=None),
            ]
        )
        mask = self.check_grammar_masks(reqs, tree, rows)
        logits = torch.zeros(batch * width, VOCAB_SIZE, device=self.device)
        logits[:, WRONG] = 10
        mask.apply(logits)
        target = sampling_argmax(logits).view(batch, width)
        # Padding deliberately matches the next legal token. Only the comparison
        # copy gets a non-matching sentinel, never the model or grammar input.
        valid_lens = async_h2d(valid, dtype=torch.int32, device=self.device)
        padding = torch.arange(width, device=self.device)[None, :] > valid_lens[:, None]
        candidates = rows.masked_fill(padding, -1)
        self.check_ranks("valid lengths", valid_lens)
        self.check_ranks("candidate IDs", candidates)
        self.check_ranks("target argmax", target)
        predict, slots, counts, _ = _verify_outputs(
            rows=batch * width, bs=batch, depth=width, device=self.device, packed=False
        )
        verify_tree_greedy_func(
            predicts=predict,
            accept_index=slots,
            accept_token_num=counts,
            candidates=candidates,
            retrieve_index=indices,
            retrieve_next_token=child,
            retrieve_next_sibling=sibling,
            target_predict=target,
        )
        self.check_results(counts, slots, predict, expected)
        self.check_commit_inputs(seq_lens, counts + 1, slots, predict, expected)
        if self.device.type == "cuda":
            self.check_fused_chain(
                rows=rows,
                padding=padding,
                seq_lens=seq_lens,
                target=target,
                expected=expected,
            )
        self.assertEqual(tree.resolve()[2][:, 1:].tolist(), drafts)
        self.assertEqual(
            positions.view(batch, width).tolist(),
            [list(range(n, n + width)) for n in lengths],
        )
        for req in reqs[:-1]:
            self.assertEqual(req.grammar.accepted_tokens, [ROOT])
        self.check_next_step(reqs[3], expected[3], width)
        offset = 0
        for length in lengths:
            end = offset + width * (length + width)
            actual = tree_mask[offset:end].cpu().view(width, length + width)
            causal = torch.ones_like(actual).tril(diagonal=length)
            torch.testing.assert_close(actual, causal)
            offset = end

    def check_fused_chain(self, *, rows, padding, seq_lens, target, expected):
        batch, width = rows.shape
        mask, positions, indices, child, sibling, tokens, _, _ = build_chain_tree(
            rows[:, 0], rows[:, 1:], seq_lens
        )
        self.assertEqual(tokens.view_as(rows).tolist(), rows.tolist())
        causal = torch.ones(batch, width, width, dtype=torch.bool).tril()
        torch.testing.assert_close(mask.cpu().view_as(causal), causal)
        torch.testing.assert_close(
            positions.cpu().view_as(rows), seq_lens.cpu()[:, None] + torch.arange(width)
        )
        predict, slots, counts, _ = _verify_outputs(
            rows=batch * width,
            bs=batch,
            depth=width,
            device=self.device,
            packed=False,
            init=False,
        )
        accept_lens, slots = chain_accept(
            predict=predict,
            accept_index=slots,
            num_correct_drafts=counts,
            candidates=tokens.view_as(rows).masked_fill(padding, -1),
            retrieve_index=indices,
            retrieve_next_token=child,
            retrieve_next_sibling=sibling,
            target_predict=target,
            bonus_target=target,
            simulated_acc_len=None,
            real_draft_tokens=False,
            verify=True,
            finish=True,
        )
        torch.testing.assert_close(accept_lens, counts + 1)
        self.check_results(counts, slots, predict, expected)
        self.check_commit_inputs(seq_lens, accept_lens, slots, predict, expected)

    def check_ranks(self, name, tensor):
        if self.world_size == 2:
            packet = tensor.to(device=self.device, dtype=torch.int32).contiguous()
            peers = [torch.empty_like(packet) for _ in range(2)]
            dist.all_gather(peers, packet)
            torch.testing.assert_close(peers[0].cpu(), peers[1].cpu(), msg=name)

    def grammar_mask(self, reqs, tree):
        return build_verify_grammar_mask(
            grammars=[req.grammar for req in reqs],
            tree=tree,
            vocab_size=VOCAB_SIZE,
            device=self.device,
        )

    def check_grammar_masks(self, reqs, tree, rows):
        batch, width = rows.shape
        mask = self.grammar_mask(reqs, tree)
        self.check_ranks("packed grammar masks", mask.vocab_mask)
        packed = mask.vocab_mask.cpu().view(batch, width, -1)
        self.assertEqual(packed.dtype, torch.int32)
        self.assertEqual(packed.shape[-1], VOCAB_SIZE // 32)
        expected = torch.zeros_like(packed[0], dtype=torch.int64)
        for pos, token in enumerate(LETTERS[:width]):
            expected[pos, token // 32] = 1 << (token % 32)
        torch.testing.assert_close(packed[0], expected.int())
        self.assertTrue((packed[-1] == -1).all().item())

        # DFlash and DSpark synthesize the links on the host. Both paths
        # must restore the matcher before a second traversal of the same batch.
        linear = HostVerifyTree.from_block(rows)
        for device_field, linear_field in zip(
            tree.resolve(), linear.resolve(), strict=True
        ):
            torch.testing.assert_close(device_field, linear_field)
        linear_mask = self.grammar_mask(reqs, linear)
        torch.testing.assert_close(mask.vocab_mask.cpu(), linear_mask.vocab_mask.cpu())
        if self.device.type == "cuda":
            from sglang.srt.speculative.ngram_worker import _derive_tree_links

            ancestors = torch.ones((batch, width, width), dtype=torch.bool).tril()
            child, sibling = _derive_tree_links(ancestors.numpy(), batch, width)
            host_tree = HostVerifyTree.from_host(child, sibling, rows.cpu())
            host_mask = self.grammar_mask(reqs, host_tree)
            torch.testing.assert_close(
                mask.vocab_mask.cpu(), host_mask.vocab_mask.cpu()
            )
        return mask

    def check_next_step(self, req, tokens, width):
        for token in tokens:
            req.grammar.accept_token(token)
        remaining = LETTERS[len(tokens) :]
        drafts = (remaining + [WRONG] * width)[: width - 1]
        rows = async_h2d([[tokens[-1], *drafts]], dtype=torch.long, device=self.device)
        mask = self.grammar_mask([req], HostVerifyTree.from_block(rows))
        logits = torch.zeros(width, VOCAB_SIZE, device=self.device)
        logits[:, WRONG] = 10
        mask.apply(logits)
        expected = (remaining + [EOS])[:width]
        self.assertEqual(sampling_argmax(logits).tolist()[: len(expected)], expected)
        self.assertEqual(req.grammar.accepted_tokens, [ROOT, *tokens])

    def check_commit_inputs(self, seq_lens, accept_lens, slots, predict, expected):
        batch, width = slots.shape
        bonus = torch.empty_like(accept_lens)
        fill_bonus_tokens_func(predict[slots], accept_lens, bonus, width, batch)
        self.assertEqual(bonus.tolist(), [row[-1] for row in expected])
        if self.device.type != "cuda":
            return

        # The CUDA fast path also prepares the indices for draft extend and
        # recurrent state tracking. Rows starting at 15 and 127 cross a boundary.
        new_lens, fused_bonus, (last, track), (correct, select, ids) = (
            prepare_verify_commit_outputs(
                predict,
                slots,
                accept_lens,
                seq_lens,
                num_draft_tokens=width,
                mamba_track_interval=16,
            )
        )
        torch.testing.assert_close(fused_bonus, bonus)
        torch.testing.assert_close(new_lens, seq_lens + accept_lens)
        self.assertEqual(track.tolist(), [-1, 0, -1, -1, 0, -1, -1])
        self.assertEqual(last.tolist(), [len(row) - 1 for row in expected])
        self.assertEqual(correct.tolist(), last.tolist())
        self.assertEqual(
            select.tolist(),
            [i * width + len(row) - 1 for i, row in enumerate(expected)],
        )
        self.assertEqual(ids[select].tolist(), bonus.tolist())

    def check_results(self, counts, slots, predict, expected):
        width = slots.shape[1]
        accept_lens = counts.cpu().long() + 1
        slots = slots.cpu().long()
        active = torch.arange(width)[None, :] < accept_lens[:, None]
        token_ids = predict.cpu()[slots.clamp(0, predict.numel() - 1)].masked_fill(
            ~active, -1
        )
        self.check_ranks("accept lengths", accept_lens)
        self.check_ranks("accept indices", slots.masked_fill(~active, -1))
        self.check_ranks("accept tokens", token_ids)
        self.assertEqual(accept_lens.tolist(), list(map(len, expected)))
        for row, tokens in enumerate(expected):
            start = row * width
            self.assertEqual(
                slots[row, : len(tokens)].tolist(),
                list(range(start, start + len(tokens))),
            )
            self.assertEqual(token_ids[row, : len(tokens)].tolist(), tokens)


if __name__ == "__main__":
    unittest.main()
