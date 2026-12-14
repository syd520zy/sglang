"""Linear, greedy drafts in the target model's vocabulary."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import msgspec
import numpy as np
import torch

from sglang.srt.speculative.gaad_planner import GrammarDraft, plan_grammar_draft
from sglang.srt.utils.device import async_d2h, async_h2d

if TYPE_CHECKING:
    from xgrammar import GrammarMatcher

    from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.sampling.host_verify_tree import HostVerifyTree

logger = logging.getLogger(__name__)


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
    """Plan active rows after the scheduler commits the previous grammar batch.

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

    def limit_children(self, children: torch.Tensor) -> None:
        # The root is node zero. Neither mask traversal nor greedy acceptance
        # may reach a padding ID, even when it matches the next target token.
        children.masked_fill_(children > self.valid_lens[:, None], -1)


def active_matcher(grammar: BaseGrammarObject | None) -> GrammarMatcher | None:
    from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
    from sglang.srt.constrained.xgrammar_backend import XGrammarGrammar

    if isinstance(grammar, ReasonerGrammarObject):
        if not grammar._is_generation():
            return None
        grammar = grammar.grammar
    if (
        not isinstance(grammar, XGrammarGrammar)
        or grammar.finished
        or grammar.is_terminated()
    ):
        return None
    return grammar.matcher


def plan_model_batch(
    batch: ScheduleBatch, draft_tokens: torch.Tensor, *, topk: int, width: int
) -> DraftBatch | None:
    """Use the launch order and the same committed prefix as standalone GaaD."""
    info = batch.sampling_info
    if topk != 1 or not info.facts.all_greedy or not info.grammars:
        return None
    remaining = [
        req.sampling_params.max_new_tokens - len(req.output_ids) for req in batch.reqs
    ]
    if any(n <= 0 for n in remaining):
        return None
    plan = plan_linear_drafts(
        draft_tokens=draft_tokens,
        matchers=[active_matcher(g) for g in info.grammars],
        remaining_tokens=remaining,
        vocab_size=info.vocab_size,
        width=width,
        topk=topk,
        all_greedy=info.facts.all_greedy,
    )
    if plan is not None and logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "GaaD model draft batch: rows=%d width=%d valid=%d grammar=%d",
            len(plan.rows),
            width,
            sum(len(row.token_ids) for row in plan.rows),
            sum(sum(row.from_grammar) for row in plan.rows),
        )
    return plan


def merge_block_drafts(
    batch: ScheduleBatch, tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, HostVerifyTree | None]:
    """Keep the fixed forward width and cut both host traversal and device accept."""
    from sglang.srt.sampling.host_verify_tree import HostVerifyTree

    width = tokens.shape[1]
    plan = plan_model_batch(batch, tokens[:, 1:], topk=1, width=width)
    if plan is None:
        return tokens, None, None
    staged = plan.stage(device=tokens.device)
    merged = torch.cat((tokens[:, :1], staged.tokens.to(tokens.dtype)), dim=1)
    lengths = np.array([len(row.token_ids) for row in plan.rows])
    links = np.arange(1, width + 1, dtype=np.int64)
    children = torch.from_numpy(np.where(links <= lengths[:, None], links, -1))
    tree = HostVerifyTree.from_device(children, torch.full_like(children, -1), merged)
    # A verification cutoff counts the root. The final logit supplies the bonus.
    return merged, staged.valid_lens + 1, tree


def merge_ngram_drafts(
    batch: ScheduleBatch, tokens: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rewrite only live grammar rows of a breadth-one BFS result on the host."""
    info = batch.sampling_info
    if not info.facts.all_greedy or not info.grammars:
        return tokens, mask
    bs = len(batch.reqs)
    rows = tokens.reshape(bs, -1)
    width = rows.shape[1]
    trees = mask.reshape(bs, width, width)
    for i, req in enumerate(batch.reqs):
        matcher = active_matcher(info.grammars[i])
        remaining = req.sampling_params.max_new_tokens - len(req.output_ids)
        if matcher is None or remaining < 1:
            continue
        # fillResult pads with zero-valued children of the root. A singleton
        # zero is ambiguous, so conservatively leave that choice to the target.
        depth = int(trees[i].sum(axis=1).max()) - 1
        if depth == 1 and rows[i, 1] == 0:
            depth = 0
        draft = rows[i, 1 : depth + 1].tolist()
        plan = plan_grammar_draft(
            matcher=matcher,
            vocab_size=info.vocab_size,
            max_draft_tokens=width - 1,
            remaining_tokens=remaining,
            draft_tokens=draft,
        )
        n = len(plan.token_ids)
        rows[i, 1 : n + 1] = plan.token_ids
        rows[i, n + 1 :] = 0
        # Unreachable slots attend only to themselves, as in standalone GaaD.
        trees[i].fill(False)
        np.fill_diagonal(trees[i], True)
        trees[i, : n + 1, : n + 1] = np.tri(n + 1, dtype=bool)
        logger.debug(
            "GaaD NGRAM draft: width=%d depth=%d valid=%d grammar=%d",
            width,
            depth,
            n,
            sum(plan.from_grammar),
        )
    return tokens, mask
