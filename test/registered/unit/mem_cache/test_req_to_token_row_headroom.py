import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.mem_cache.allocation import alloc_for_spec_decode
from sglang.srt.mem_cache.allocation_sizing import (
    decode_alloc_lens,
    get_req_to_token_headroom,
)
from sglang.srt.runtime_context import get_schedule, get_spec, reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# (algorithm, num_steps, topk, num_draft_tokens)
_SPEC_CONFIGS = [
    ("EAGLE", 3, 1, 4),
    ("EAGLE", 3, 1, 9),
    ("EAGLE3", 3, 1, 9),
    ("EAGLE", 5, 8, 64),
    ("DFLASH", 1, 1, 9),
    ("DSPARK", 1, 1, 9),
    ("NGRAM", 9, 1, 9),
    ("NGRAM", 1, 8, 16),
    ("UNO", 1, 1, 8),
]


class TestRowHoldsDecodeAllocation(CustomTestCase):
    def setUp(self):
        super().setUp()
        setup_allocator_context()
        self.addCleanup(reset_context)

    def test_spec_decode_allocation_fits_the_row(self):
        for algorithm, steps, topk, draft in _SPEC_CONFIGS:
            for page_size in (1, 16, 64, 128):
                with (
                    self.subTest(
                        algorithm=algorithm,
                        steps=steps,
                        topk=topk,
                        draft=draft,
                        page_size=page_size,
                    ),
                    get_spec().override(
                        speculative_algorithm=algorithm,
                        speculative_num_steps=steps,
                        speculative_eagle_topk=topk,
                        speculative_num_draft_tokens=draft,
                    ),
                    get_schedule().override(page_size=page_size),
                ):
                    headroom = get_req_to_token_headroom()
                    # A request at the context length, at every page phase of it.
                    context_lens = range(1000, 1000 + page_size)
                    reqs = [
                        SimpleNamespace(
                            kv=SimpleNamespace(
                                kv_committed_len=context_len,
                                kv_allocated_len=context_len,
                            )
                        )
                        for context_len in context_lens
                    ]
                    _, nxt_kv_lens, _ = decode_alloc_lens(reqs, page_size=page_size)
                    for context_len, nxt_kv_len in zip(context_lens, nxt_kv_lens):
                        # Two overlapping verify windows must fit even when the
                        # chain is longer than the number of model draft steps.
                        self.assertGreaterEqual(nxt_kv_len, context_len + 2 * draft)
                        self.assertEqual(nxt_kv_len % page_size, 0)
                        self.assertLessEqual(nxt_kv_len, context_len + headroom)

    def test_partial_commit_reuses_the_wide_allocation(self):
        # 102 + 8 committed drafts + two 9-token windows fill the page.
        # The bonus token from a full match pushes only the last row over.
        with (
            get_spec().override(
                speculative_algorithm="EAGLE3",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=9,
            ),
            get_schedule().override(page_size=128),
        ):
            reqs = [
                SimpleNamespace(
                    kv=SimpleNamespace(kv_committed_len=102 + n, kv_allocated_len=128)
                )
                for n in (1, 8, 9)
            ]
            current, next_lens, needed = decode_alloc_lens(reqs, page_size=128)
            self.assertEqual(current, [128, 128, 128])
            self.assertEqual(next_lens, [128, 128, 256])
            self.assertEqual(needed, 128)


class TestSpecDecodeAllocationRowGuard(CustomTestCase):
    def _alloc(self, tree_cache, req_to_token, *, nxt_kv_len: int, num_needed: int):
        alloc_for_spec_decode(
            tree_cache,
            SimpleNamespace(req_to_token=req_to_token),
            reqs=[SimpleNamespace(kv=MagicMock())],
            req_pool_indices=torch.tensor([0]),
            cur_kv_lens=torch.tensor([0]),
            cur_kv_lens_cpu=torch.tensor([0]),
            nxt_kv_lens=torch.tensor([nxt_kv_len]),
            nxt_kv_lens_cpu=torch.tensor([nxt_kv_len]),
            num_needed_tokens=num_needed,
        )

    def test_allocation_past_the_row_raises_before_allocating(self):
        tree_cache = MagicMock()
        req_to_token = torch.zeros((2, 8), dtype=torch.int32)
        # Filling the row exactly is legal.
        self._alloc(tree_cache, req_to_token, nxt_kv_len=8, num_needed=0)
        with self.assertRaisesRegex(RuntimeError, "row width"):
            self._alloc(tree_cache, req_to_token, nxt_kv_len=9, num_needed=9)
        self.assertEqual(tree_cache.mock_calls, [])
        self.assertEqual(int(req_to_token.count_nonzero()), 0)


if __name__ == "__main__":
    unittest.main()
