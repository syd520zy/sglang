"""Linear, greedy drafts in the target model's vocabulary."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import msgspec
import numpy as np
import torch

from sglang.srt.speculative.gaad_planner import GrammarDraft, plan_grammar_draft
from sglang.srt.utils.device import async_d2h, async_h2d, is_pin_memory_available

if TYPE_CHECKING:
    from xgrammar import GrammarMatcher

    from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.sampling.host_verify_tree import HostVerifyTree
    from sglang.srt.sampling.verify_accept import TreeAccept
    from sglang.srt.speculative.eagle_info import EagleVerifyInput

logger = logging.getLogger(__name__)


class DraftBatch(msgspec.Struct, frozen=True):
    """Host rows exclude the committed root. Width includes it."""

    rows: tuple[GrammarDraft, ...]
    width: int
    vocab_size: int

    def host_tree(self, batch: ScheduleBatch) -> HostVerifyTree | None:
        """Reuse the committed roots and CPU plan for grammar traversal."""
        from sglang.srt.sampling.host_verify_tree import HostVerifyTree

        # With early grammar retirement the final output token is the root.
        # A launch without a committed root must use the device tree instead.
        if any(not req.output_ids or req.inflight_steps > 1 for req in batch.reqs):
            return None
        tokens = np.zeros((len(self.rows), self.width), dtype=np.int64)
        lengths = np.empty(len(self.rows), dtype=np.int64)
        for i, (req, row) in enumerate(zip(batch.reqs, self.rows, strict=True)):
            n = len(row.token_ids)
            tokens[i, 0] = req.output_ids[-1]
            tokens[i, 1 : n + 1] = row.token_ids
            lengths[i] = n
        links = np.arange(1, self.width + 1, dtype=np.int64)
        children = np.where(links <= lengths[:, None], links, -1)
        return HostVerifyTree.from_host(
            torch.from_numpy(children),
            torch.from_numpy(np.full_like(children, -1)),
            torch.from_numpy(tokens),
        )

    def stage(self, *, device: torch.device, pad_token: int = 0) -> DeviceDraft:
        if not 0 <= pad_token < self.vocab_size:
            raise ValueError("Padding must be a legal embedding index")
        if device.type in ("cpu", "cuda"):
            # One contiguous copy. Keep IDs and lengths in separate, aligned
            # regions so both device views retain the original kernel ABI.
            bs, steps = len(self.rows), self.width - 1
            size = bs * steps
            pin = is_pin_memory_available(device)
            host = torch.empty(size + (bs + 1) // 2, dtype=torch.int64, pin_memory=pin)
            array = host.numpy()
            ids = array[:size].reshape(bs, steps)
            ids.fill(pad_token)
            lengths = array[size:].view(np.int32)
            lengths.fill(0)
            for i, row in enumerate(self.rows):
                n = len(row.token_ids)
                ids[i, :n] = row.token_ids
                lengths[i] = n
            packed = host.to(device, non_blocking=pin)
            return DeviceDraft(
                tokens=packed[:size].view(bs, steps),
                valid_lens=packed[size:].view(torch.int32)[:bs],
            )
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
    first_jumps: Sequence[Sequence[int] | None] | None = None,
) -> DraftBatch:
    """Plan active rows after the scheduler commits the previous grammar batch.

    None preserves an ineligible row's budgeted model prefix. An empty plan from a
    matcher verifies only the root. The caller removes finished requests
    and computes remaining output budgets from the committed prefixes.
    """
    if width < 2 or vocab_size < 1 or not model_drafts:
        raise ValueError("Expected a nonempty batch, a vocabulary and draft capacity")
    rows = []
    for draft, matcher, remaining, jump in zip(
        model_drafts,
        matchers,
        remaining_tokens,
        first_jumps if first_jumps is not None else [None] * len(model_drafts),
        strict=True,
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
                first_jump=jump,
            )
        rows.append(row)
    return DraftBatch(tuple(rows), width, vocab_size)


def _copy_model_drafts(draft_tokens: torch.Tensor):
    if draft_tokens.ndim != 2 or draft_tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a matrix of model token IDs")
    host = async_d2h(draft_tokens)
    done = None
    if not draft_tokens.is_cpu:
        done = torch.get_device_module(draft_tokens.device).Event()
        done.record()
    return host, done


def read_model_drafts(draft_tokens: torch.Tensor) -> list[list[int]]:
    """Read one [batch, model steps] tensor after target vocabulary mapping."""
    host, done = _copy_model_drafts(draft_tokens)
    if done is not None:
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
    host, done = _copy_model_drafts(draft_tokens)
    # The first jump reads only the committed FSM. Overlap it with the draft
    # forward and D2H, but never read the host buffer before its event.
    first_jumps = [
        matcher.find_jump_forward_tokens()
        if matcher is not None and remaining > 1 and not matcher.is_terminated()
        else None
        for matcher, remaining in zip(matchers, remaining_tokens, strict=True)
    ]
    if done is not None:
        done.synchronize()
    return plan_draft_rows(
        model_drafts=host.tolist(),
        first_jumps=first_jumps,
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


def check_tp_verify(
    verify_input: EagleVerifyInput, accept: TreeAccept, group: GroupCoordinator
) -> None:
    """Fail before KV commit if independent Ascend TP2 decisions diverge."""
    active = accept.accept_mask()
    slots = accept.accept_index.masked_fill(~active, -1)
    # A top-k 1 tree accepts a contiguous prefix. Never index device memory
    # through untrusted slots: one bad rank must still enter the collective.
    expected = torch.arange(slots.numel(), device=slots.device).view_as(slots)
    invalid = (active & (slots != expected)).any(dim=1)
    invalid |= (accept.accept_lens < 1) | (accept.accept_lens > accept.width)
    tokens = accept.tokens.view_as(slots).masked_fill(~active, -1)
    local = torch.cat(
        [
            tensor.reshape(slots.size(0), -1).to(torch.int64)
            for tensor in (
                verify_input.draft_token,
                verify_input.retrieve_next_token,
                verify_input.retrieve_next_sibling,
                accept.accept_lens,
                tokens,
                invalid,
            )
        ],
        dim=1,
    )
    left, right = group.all_gather(local, dim=0).chunk(2)
    # A malformed path must fail even if both ranks made the same mistake.
    failed = (left != right).any(dim=1) | left[:, -1].bool()
    if failed.any().item():
        row = failed.int().argmax().item()
        raise RuntimeError(
            f"GaaD TP2 invalid or divergent candidate tree or greedy accept path at batch row {row}"
        )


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


def merge_mtp_drafts(
    batch: ScheduleBatch, draft_tokens: torch.Tensor, pending
) -> DeviceDraft | None:
    """Overlay forced prefixes without waiting for the model draft on the CPU.

    At the first choice, leave the model suffix to masked target verification.
    A changed prefix invalidates the rest of that row's model predictions.
    """
    info = batch.sampling_info
    if not info.facts.all_greedy or not info.grammars:
        return None
    steps = draft_tokens.shape[1]
    rows = []
    changed = False
    for req, grammar in zip(batch.reqs, info.grammars, strict=True):
        matcher = active_matcher(grammar)
        limit = steps
        prefix = ()
        if matcher is not None:
            remaining = (
                req.sampling_params.max_new_tokens
                - len(req.output_ids)
                - len(pending.get(req, ()))
            )
            limit = max(0, min(steps, remaining - 1))
            prefix = plan_grammar_draft(
                matcher=matcher,
                vocab_size=info.vocab_size,
                max_draft_tokens=limit,
                remaining_tokens=remaining,
            ).token_ids
        n = len(prefix)
        changed |= n > 0 or limit < steps
        rows.append(prefix + (-1,) * (steps - n) + (n, limit))
    if not changed:
        return None
    data = async_h2d(rows, dtype=draft_tokens.dtype, device=draft_tokens.device)
    forced = data[:, :steps]
    tokens = torch.where(forced >= 0, forced, draft_tokens)
    differs = (tokens != draft_tokens).any(dim=1)
    lengths = torch.where(differs, data[:, steps], data[:, steps + 1])
    return DeviceDraft(tokens=tokens, valid_lens=lengths)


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
    # Breadth one applies per trie anchor. Merging different anchors can
    # still produce siblings. Only extend a single contiguous path.
    # fillResult appends zero-valued root children. A zero below a real
    # parent is unambiguous. Leave a lone ambiguous zero to the target.
    sizes = trees.sum(axis=2)
    columns = np.arange(width)
    last_nodes = np.where((rows != 0) | (sizes > 2), columns, 0).max(axis=1)
    triangle = None
    for i, req in enumerate(batch.reqs):
        remaining = req.sampling_params.max_new_tokens - len(req.output_ids)
        last = int(last_nodes[i])
        # A full corpus tree has no room for an extension. The ordinary
        # masked target verification still rejects any illegal prediction.
        if last == width - 1 and remaining >= width:
            continue
        matcher = active_matcher(info.grammars[i])
        if matcher is None or remaining < 1:
            continue
        if sizes[i, last] != last + 1:
            # The last live node does not see every preceding node.
            # Cap branches by path length, not by their physical index.
            cut = (columns > last) | (sizes[i] > remaining)
            rows[i, cut] = 0
            trees[i, cut] = 0
            trees[i, cut, cut] = 1
            continue
        depth = last
        # A grammar jump can encode the same text with different token
        # boundaries. Keep the corpus prefix and only extend at its end.
        limit = min(width - 1, remaining - 1)
        n = min(depth, limit)
        prefix = n
        if n < limit:
            cursor = matcher.fork() if n else matcher
            for j, token in enumerate(rows[i, 1 : n + 1].tolist()):
                if cursor.is_terminated() or not cursor.accept_token(token):
                    prefix = n = j
                    break
            if not cursor.is_terminated():
                jump = cursor.find_jump_forward_tokens() or ()
                for token in jump[: limit - n]:
                    if not 0 <= token < info.vocab_size:
                        break
                    n += 1
                    rows[i, n] = token
        if n < depth:
            rows[i, n + 1 :] = 0
        # Short rows must lose the corpus's root-to-padding edges even if
        # there was no change in the prefix. Full chains need no mask edits.
        if n < width - 1 or depth < n:
            if triangle is None:
                triangle = np.tri(width, dtype=trees.dtype)
            trees[i, : n + 1] = triangle[: n + 1]
            trees[i, n + 1 :] = 0
            np.fill_diagonal(trees[i, n + 1 :, n + 1 :], 1)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "GaaD NGRAM draft: width=%d depth=%d valid=%d grammar=%d",
                width,
                depth,
                n,
                n - prefix,
            )
    return tokens, mask
