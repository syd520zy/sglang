# Grammar-aware drafting integration notes

Scope for [#57870](https://github.com/sgl-project/sglang/issues/57870) at
`78d3f78f3f` with [T1](https://github.com/sgl-project/sglang/pull/57976)
at `a9bfbcee5c`. The adapter is exercised by the [standalone checks](README.md).
No server flag or worker call site is enabled. Start with greedy top-k 1,
XGrammar JSON Schema and required tool calls using the full target LM head.

## What the shared components must provide

- `speculative/gaad_adapter.py::plan_linear_drafts` accepts target-vocabulary
  proposals without the committed root. Non-greedy, branching and wholly
  ineligible batches bypass the transfer. Within a mixed batch a missing
  matcher preserves the budgeted model prefix. An empty T1 plan verifies
  only the root. T1 marks forced positions even when the model agrees.
  `count_grammar_accept` excludes the target bonus from accepted draft counts.
- T2 must expose the committed prefix before planning. Under overlap,
  `sampling/sampling_pipeline.py::VerifyStep.adjust` can call the barrier
  after the target launch. That is too late for the planner. Reuse
  `Scheduler._sampling_barrier` and the memoized `resolve_output_ids` for
  both prefill and decode. Preserve pending IDs for custom processors,
  check iteration IDs after retraction, and remove finished requests.
  Pass XGrammar matchers at their committed state. T1 forks a matcher
  when validating a model token. A fresh grammar would lose the prefix.
- Agree on the maximum verification width, per-row validity and behavior at
  context limits, EOS, retraction and mixed batches before enabling the worker.
  Publish the capacity before KV allocation and graph capture. Without this
  contract an adapter cannot safely widen the chain at verify time.

## MTP and EAGLE3

Paths below are relative to `python/sglang/srt` unless otherwise noted.
Let M be model draft steps, D be target input width including the root, and
L be valid candidates excluding the root. For a linear chain, 0 ≤ L < D.
At most L drafts can match. The accepted run includes one target bonus.

1. Resolve the algorithm in `arg_groups/speculative_hook.py`. Ordinary NEXTN
   uses the EAGLE path. Top-k 1 currently forces D = M + 1. Passing M = 3 and
   D = 9 on the command line logs a warning and resets the width to 4.
   Keep M = 3 for model buffers and draft graphs. Use D for verify and extend.
2. In `speculative/eagle_worker_v2.py` and `multi_layer_eagle_worker_v2.py`,
   take proposals after target-ID mapping and before
   `eagle_worker_common.build_eagle_verify_input`. Replace the chain and
   rebuild parent and selected indices together. A depth D − 1 chain uses
   parents −1 through D − 3 and selected indices 0 through D − 2 for D > 2.
   Do not reuse a model-only mask, positions or retrieval links.
   The CUDA `QLEN_ONLY` shortcut also writes cache locations and optional
   mRoPE positions. It checks D = M + 1 and the shape of the draft tensor.
   `DeviceDraft.build_verify_input` passes the actual depth D − 1 to the
   shared builder. Only call it once the backend has reserved width D.
3. `eagle_info.EagleVerifyInput.max_tree_depth` is currently M + 1.
   `eagle_utils._verify_outputs` sizes accept indices by that depth. A full
   eight-draft match needs nine indices including the bonus. Keep the physical
   stride D across attention, target logits, verification and result unpacking.
   Gate fixed-depth fused paths and graph replay until their shapes and
   validity handling agree with the generic path.
4. Feed only legal vocabulary IDs to embeddings and grammar traversal.
   The adapter cuts retrieval links after L before `HostVerifyTree.from_device`
   and greedy acceptance. Padding can match a greedy prediction, so both
   consumers must see the same truncated links. The independent kernel
   control uses −1 only on a comparison copy. A later CPU output trim
   cannot repair incorrect bonus tokens, hidden states or KV commits.
5. `eagle_worker_common.prepare_for_draft` plans the write window and slices
   draft writes to M. For top-k 1, `mem_cache/allocation_sizing.py` reserves
   two overlapping windows via `get_decode_ahead` and `decode_alloc_targets`.
   With M = 3, raising the capacity from 4 to 9
   raises the minimum reserve from 8 to 18 before page rounding. Check real
   page transitions, context tails and release after cancellation on device.
6. Follow `run_eagle_verify` through bonus selection, Mamba updates and draft
   extend. Select the last accepted hidden state at row × D + accept_len − 1,
   including each multi-layer path. Check `batch_result_processor.py` uses
   the actual output stride and commits only the grammar-retained prefix.
   Exercise the next decode after a partial match. Compare graph-off first,
   then graph-on and overlap with the same requests and weights.

## Ascend

Stage int64 candidates with `utils.device.async_h2d`. The existing
`sampling/host_verify_tree.py` copies tree links and IDs back asynchronously.
`sampling/grammar_mask.py::build_verify_grammar_mask` resolves the event
before host traversal. Preserve stream ordering and
buffer ownership. Start with uniform D as used in
`hardware_backend/npu/attention/ascend_backend.py`. Check packed int32 mask
boundaries via `constrained/xgrammar_backend.py` and the NPU sampler.
`python/sglang/kernels/ops/speculative/spec_tree.py` dispatches tree creation
and greedy verify to `sgl_kernel_npu`. Verify the deployed package at both
widths before deciding whether a kernel change is needed.

In the Ascend backend, target verification can read the current input's
`draft_token_num` while draft extend uses the configured width to construct
`actual_seq_lengths_q`. Changing only the target width would leave the two
steps with different query offsets. Keep the same physical width on both
sides and bound acceptance by the valid prefix. Validate the bonus lookup
using `accept_index.shape[1]` as its stride. Check the next decode after
one-token, partial and full commits before enabling graph replay.

Check rank-local results before adding any synchronization. If TP2 diverges,
compare proposal IDs and lengths first, then masks, target argmax and accepted
indices at the first failing step. Distinguish a planner disagreement from a
target prediction difference. The greedy HIP broadcast in `eagle_utils.py`
does not establish Ascend behavior. Require separate runs on 910B and 910C.

## Later algorithms

| Algorithm | First experiment | Additional dependencies |
| --- | --- | --- |
| DFlash | Replace the fixed-width block before `HostVerifyTree.from_block` and flattening in `dflash_worker_v2.py`. | Keep full logits for grammar. Rebuild or disable selection based on old draft scores. Defer ragged planning and changing block size. |
| DSpark | Start in the grammar-aware eager path in `dspark_components/dspark_worker_v2.py`. | Keep the folded epilogue disabled. Reconcile block scores, rank agreement and recurrent-state updates after replacing candidates. |
| NGRAM | Restrict `ngram_worker.py` to a linear host proposal first. | Rebuild the trie-derived mask and retrieval links together. The current platform guard excludes NPU and grammar overlap differs from EAGLE. Tree support and Ascend admission need separate validation. |

The baseline client checks the resolved algorithm and width. In
`arg_groups/speculative_hook.py`, both block algorithms resolve to one draft
step and top-k 1. DFlash counts the root in its block size. DSpark adds the
root to gamma and can read the verify IDs from a folded draft graph. Replacing
only `draft_tokens` misses that second source. In static mode build a fresh
root-plus-prefix row for both sources before constructing the grammar tree.
NGRAM derives top-k from maximum BFS breadth and copies both host arrays
before reconstructing the device links. Apply any future edit before those
copies and preserve the same host arrays for `_derive_tree_links`.

For each algorithm compare feature off and on at the same revision. Require
positive grammar proposal counts, exact greedy output IDs and finish reasons,
and no TP2 disagreement before reporting performance. Report fallbacks and
actual valid proposals separately so fixed-width padding cannot inflate the
proposal denominator.
