# Grammar-aware drafting integration notes

Scope for [#57870](https://github.com/sgl-project/sglang/issues/57870) at
`78d3f78f3f` with [T1](https://github.com/sgl-project/sglang/pull/57976)
at `a9bfbcee5c` and standalone T2 at `8d74860c42`. The [test guide](README.md)
covers the original baselines and opt-in mixed drafts.

## Current integration

- The `--speculative-gaad` flag keeps the selected NEXTN/EAGLE, EAGLE3,
  DFlash, DSpark or NGRAM worker.
  CUDA TP1 supports these workers. Experimental single-node Ascend TP1/TP2
  covers the EAGLE family only. Use fixed steps, top-k 1 and XGrammar.
  Rejection sampling, simulated acceptance and block verification are excluded.
  Leave the flag off for other configurations.
- With CUDA overlap, NEXTN/EAGLE launches the model draft first and calls
  the sampling barrier before `merge_mtp_drafts` reads the grammar. Subtract
  pending output IDs from the remaining budget and reserve one bonus. Only
  the forced prefix and its limits cross to the device. Keep the model suffix
  at a choice if its prefix agrees, otherwise cut the chain at the end of the
  jump. Masked target verification still checks every reachable token. This
  path can miss a later jump after a choice within the same step.
- For the other mixed workers, `ScheduleBatch.grammar_needs_sync` requests
  early retirement before planning. The result processor owns grammar
  advancement in both paths.
- `speculative/gaad_adapter.py::plan_model_batch` uses the launch-ordered
  matchers and remaining budgets. Non-greedy and wholly ineligible batches
  bypass the transfer. Within a mixed batch an ineligible row keeps its
  budgeted model prefix. A zero-length plan verifies only the root.
  The first grammar jump can run while model IDs are in flight to the host.
  The planner waits on the copy event before reading them. CUDA stages the
  merged IDs and valid lengths in a single contiguous transfer.
- The target still verifies all reachable proposals. T1 marks forced
  positions even when the model agrees. The per-batch debug log reports
  these proposals before verification. The host helper
  `count_grammar_accept` excludes the target bonus.

## MTP and EAGLE3

Paths below are relative to `python/sglang/srt` unless otherwise noted.
Let M be model draft steps, D be target input width including the root, and
L be valid candidates excluding the root. For a linear chain, 0 ≤ L < D.
At most L drafts can match. The accepted run includes one target bonus.

1. Resolve the algorithm in `arg_groups/speculative_hook.py`. Ordinary NEXTN
   uses the EAGLE path. Top-k 1 currently forces D = M + 1. Passing M = 3 and
   D = 9 on the command line logs a warning and resets the width to 4.
   Independent model and target widths require additional KV, graph and
   draft-extend support. A width-nine operator test exercises the verifier
   in isolation.
2. Both `speculative/eagle_worker_v2.py` and `multi_layer_eagle_worker_v2.py`
   pass target-vocabulary IDs to `eagle_worker_common.build_eagle_verify_input`.
   With top-k 1, the parent and selected indices are independent of token
   values. Stage the merged IDs before constructing the tree and preserve
   the original allocation and iteration IDs. The CUDA `QLEN_ONLY` path
   also writes cache locations and optional mRoPE positions.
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

Stage int64 candidates and int32 lengths with `utils.device.async_h2d`.
Use the committed roots and the CPU plan for grammar traversal when possible.
Otherwise `sampling/host_verify_tree.py` copies tree links and IDs back asynchronously.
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

Both ranks plan independently. Before committing a greedy grammar batch,
each rank checks that live accept indices form a contiguous prefix of
its own row. TP2 gathers the candidate tree, lengths, live predictions and
per-row error flags. Both ranks reject mismatches and out-of-range indices,
even identical invalid indices. This adds a collective and a host synchronization
outside the target forward graph. It never replaces one rank's output with
the other's. Use the eager trace to compare the packed masks too. If TP2 diverges,
compare proposal IDs and lengths first, then masks, target argmax and accepted
indices at the first failing step. Distinguish a planner disagreement from a
target prediction difference. The greedy HIP broadcast in `eagle_utils.py`
does not establish Ascend behavior. Require separate runs on 910B and 910C.

## Static block drafts and NGRAM

DFlash counts the root in the block size. DSpark adds it to gamma. Both use
`merge_block_drafts` before binding the verification rows. A causal target
forward sees a legal ID in every slot. The host grammar tree stops after the
planned prefix. The greedy accept kernel receives the same limit including
the root and gathers the bonus at the capped position. Even a target argmax
of zero cannot commit a padding slot.

On DSpark the input can come from the draft graph or a concatenated tensor.
The merged block supplies both the target input and the separate draft slice
used by finalization. A live plan disables folded acceptance. Both algorithms
require static verification because the original model confidence describes
the draft before merging. Sampled batches use the native path.

NGRAM supports BFS with both breadths set to one and no external corpus.
Breadth applies to each trie anchor. The merged result can have siblings.
Keep those edges intact and apply the remaining budget by path depth.
The corpus pads a short path with zero-valued root children. A trailing
zero child of the root is ambiguous, so leave it to the target. Preserve
zero IDs deeper in the tree. A contiguous chain ends at a node whose
ancestor mask includes every preceding node. Preserve an in-budget full
tree. For a short chain, replay the corpus prefix on a fork and extend
only after the last legal token. Both CPU grammar traversal
and device verification then derive links from the same mask. Rows without
an active matcher retain the original corpus result. For multi-request CUDA
batches the worker scatters the compact tree rows into one full attention
mask. Preserve the explicit mask even for linear trees when comparing
deterministic decoding across graph settings.

Use the same weights, precision, whitespace policy and verification width for
each native and combined pair. Confirm positive grammar proposal counts and
compare greedy token IDs and finish reasons. Check streaming text and usage
counts separately at each concurrency. Exclude mismatched trials from speed
claims. Mixed block and NGRAM drafts currently require CUDA TP1.
