"""Check Ascend TP2 decisions before committing grammar-assisted drafts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.sampling.verify_accept import TreeAccept
    from sglang.srt.speculative.eagle_info import EagleVerifyInput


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
    # A matching padding ID must never extend a chain on both ranks.
    children = verify_input.retrieve_next_token.view_as(slots)
    invalid |= (active[:, 1:] & (children[:, :-1] < 0)).any(dim=1)
    predictions = accept.tokens.view_as(slots)
    invalid |= (active & (predictions < 0)).any(dim=1)
    tokens = predictions.masked_fill(~active, -1)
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
    _check_tp_rows(local, group)


def check_tp_block_verify(
    candidates: torch.Tensor,
    verify_lens: torch.Tensor | None,
    correct_len: torch.Tensor,
    bonus: torch.Tensor,
    group: GroupCoordinator,
) -> None:
    """Compare independent block decisions before any rank-zero broadcast.

    The cutoff includes the root. A block commits the first correct_len
    drafts and a bonus. Even a rank without a grammar extension must join.
    """
    if group.world_size == 1:
        return
    width = candidates.shape[1]
    if verify_lens is None:
        verify_lens = torch.full_like(correct_len, width)
    invalid = (
        (verify_lens < 1)
        | (verify_lens > width)
        | (correct_len < 0)
        | (correct_len >= verify_lens)
        | (bonus < 0)
    )
    decisions = torch.stack(
        [x.to(torch.int64) for x in (verify_lens, correct_len, bonus, invalid)], dim=1
    )
    _check_tp_rows(torch.cat((candidates.to(torch.int64), decisions), dim=1), group)


def _check_tp_rows(local: torch.Tensor, group: GroupCoordinator) -> None:
    left, right = group.all_gather(local, dim=0).chunk(2)
    # A malformed path must fail even if both ranks made the same mistake.
    failed = (left != right).any(dim=1) | left[:, -1].bool()
    if failed.any().item():
        row = failed.int().argmax().item()
        raise RuntimeError(
            f"GaaD TP2 invalid or divergent candidate tree or greedy accept path at batch row {row}"
        )
