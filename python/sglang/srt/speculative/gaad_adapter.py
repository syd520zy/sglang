"""Linear, greedy MTP and EAGLE3 drafts in the target model's vocabulary."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.speculative.gaad_planner import GrammarDraft, plan_grammar_draft
from sglang.srt.utils.device import async_d2h, async_h2d

if TYPE_CHECKING:
    from xgrammar import GrammarMatcher

    from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput


class DraftBatch(msgspec.Struct, frozen=True):
    """Host rows exclude the committed root. Width includes it."""

    rows: tuple[GrammarDraft, ...]
    width: int
    vocab_size: int

    def stage(self, *, device: torch.device, pad_token: int = 0) -> DeviceDraft:
        if not 0 <= pad_token < self.vocab_size:
            raise ValueError("Padding must be a legal embedding index")
        lengths = [len(row.token_ids) for row in self.rows]
        padded = [
            row.token_ids + (pad_token,) * (self.width - 1 - length)
            for row, length in zip(self.rows, lengths, strict=True)
        ]
        return DeviceDraft(
            tokens=async_h2d(padded, dtype=torch.int64, device=device),
            valid_lens=async_h2d(lengths, dtype=torch.int32, device=device),
        )

    def count_grammar_accept(self, accept_lens: Sequence[int]) -> int:
        total = 0
        for row, length in zip(self.rows, accept_lens, strict=True):
            if not 1 <= length <= len(row.token_ids) + 1:
                raise ValueError("Acceptance must include one bonus and no padding")
            total += sum(row.from_grammar[: length - 1])
        return total


def plan_draft_rows(
    *,
    model_drafts: Sequence[Sequence[int]],
    matchers: Sequence[GrammarMatcher | None],
    remaining_tokens: Sequence[int],
    vocab_size: int,
    width: int,
) -> DraftBatch:
    """Plan active rows after the scheduler's sampling barrier.

    None preserves an ineligible row's budgeted model prefix. An empty plan from a
    matcher verifies only the root. The caller removes finished requests
    and computes remaining output budgets from the committed prefixes.
    """
    if width < 2 or vocab_size < 1 or not model_drafts:
        raise ValueError("Expected a nonempty batch, a vocabulary and draft capacity")
    rows = []
    for draft, matcher, remaining in zip(
        model_drafts, matchers, remaining_tokens, strict=True
    ):
        if remaining < 1:
            raise ValueError("No budget for the target token")
        if matcher is None:
            if len(draft) >= width or any(
                not 0 <= token < vocab_size for token in draft
            ):
                raise ValueError(
                    "Cannot preserve this model chain in the verify window"
                )
            prefix = tuple(draft[: remaining - 1])
            row = GrammarDraft(prefix, (False,) * len(prefix))
        else:
            if matcher.is_terminated():
                raise ValueError("Remove terminated requests before planning")
            row = plan_grammar_draft(
                matcher=matcher,
                vocab_size=vocab_size,
                max_draft_tokens=width - 1,
                remaining_tokens=remaining,
                draft_tokens=draft,
            )
        rows.append(row)
    return DraftBatch(tuple(rows), width, vocab_size)


def read_model_drafts(draft_tokens: torch.Tensor) -> list[list[int]]:
    """Read one [batch, model steps] tensor after target vocabulary mapping."""
    if draft_tokens.ndim != 2 or draft_tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a matrix of model token IDs")
    host = async_d2h(draft_tokens)
    if not draft_tokens.is_cpu:
        done = torch.get_device_module(draft_tokens.device).Event()
        done.record()
        done.synchronize()
    return host.tolist()


def plan_linear_drafts(
    *,
    draft_tokens: torch.Tensor,
    matchers: Sequence[GrammarMatcher | None],
    remaining_tokens: Sequence[int],
    vocab_size: int,
    width: int,
    topk: int,
    all_greedy: bool,
) -> DraftBatch | None:
    """Return None to keep the original worker path without a host transfer."""
    if topk != 1 or not all_greedy or all(m is None for m in matchers):
        return None
    return plan_draft_rows(
        model_drafts=read_model_drafts(draft_tokens),
        matchers=matchers,
        remaining_tokens=remaining_tokens,
        vocab_size=vocab_size,
        width=width,
    )


class DeviceDraft(msgspec.Struct, frozen=True):
    tokens: torch.Tensor
    valid_lens: torch.Tensor

    def build_verify_input(
        self,
        *,
        batch: ScheduleBatch,
        draft_input: EagleDraftInput,
        target_worker: TpModelWorker,
        tree_mask_mode: TreeMaskMode,
    ) -> EagleVerifyInput:
        """Build a greedy chain in an already reserved, fixed-size verify window."""
        from sglang.srt.speculative.eagle_worker_common import build_eagle_verify_input

        bs, depth = self.tokens.shape
        device = self.tokens.device
        if batch.forward_mode.is_idle() or not batch.sampling_info.facts.all_greedy:
            raise ValueError("Expected an active greedy batch")
        if batch.seq_lens.shape != (bs,) or draft_input.bonus_tokens.shape != (bs,):
            raise ValueError("Expected one sequence length and one root per draft")
        columns = torch.arange(depth, device=device)
        verify = build_eagle_verify_input(
            batch=batch,
            draft_input=draft_input,
            parent_list=(columns - 1).repeat(bs, 1),
            top_scores_index=columns.repeat(bs, 1),
            draft_tokens=self.tokens,
            draft_probs=None,
            target_worker=target_worker,
            topk=1,
            num_steps=depth,
            num_draft_tokens=depth + 1,
            tree_mask_mode=tree_mask_mode,
            device=str(device),
        )
        # Node zero is the root. Cut the edge after the last real draft so
        # neither grammar traversal nor greedy tree acceptance can reach padding.
        children = verify.retrieve_next_token
        children.masked_fill_(children > self.valid_lens[:, None], -1)
        return verify
