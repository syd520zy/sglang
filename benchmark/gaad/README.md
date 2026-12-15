# GaaD baselines and verification (SGLang #57870)

Use a dedicated Linux instance and the same checkout for the client and server.
For Ascend TP1/TP2 see [Ascend acceptance](#tp2-diagnostics-and-ascend-acceptance).
The checks exercise T1, T2, MTP/EAGLE3, static DFlash/DSpark and breadth-one NGRAM.
Collect the original baselines before enabling the model-assisted GaaD flag. See the
[integration notes](integration.md) for the worker and scheduler dependencies.

## Environment

Run from the fork root in both terminals. Use an environment with this checkout's
SGLang dependencies, requests and jsonschema. Set the actual local weight paths.
The two target models need separate plain baselines.

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export MTP_MODEL=/models/Qwen3.5-0.8B
export EAGLE_TARGET=/models/Qwen3-8B
export EAGLE_DRAFT=/models/Qwen3-8B-EAGLE3
export RUNS=/workspace/gaad-results/trial-01
```

In the client terminal, use a fresh directory for each trial. The version and
GPU records belong with the results. Confirm that the printed import path points
to the fork. The MTP checkpoint must include its draft weights and the EAGLE3
checkpoint must match the target.

```bash
set -euo pipefail
mkdir -p "$(dirname "$RUNS")"
mkdir "$RUNS"
git rev-parse HEAD > "$RUNS/revision.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$RUNS/gpu.csv"
python -c 'import sglang, torch, requests, jsonschema, xgrammar; print(sglang.__file__, torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
python -m pip list | grep -Ei '^(torch|triton|sglang|sgl-kernel|xgrammar|transformers) ' > "$RUNS/packages.txt"
python -m sglang.benchmark.serving --help > "$RUNS/serving-help.txt"
```

## Check the planner without a server

Use the checkout's XGrammar 0.2.9 pin on Linux. Earlier baseline environments
need a fresh dependency check before running T1.

```bash
python -c 'from importlib.metadata import version; from xgrammar import GrammarMatcher; assert version("xgrammar") == "0.2.9"; assert all(hasattr(GrammarMatcher, name) for name in ("fork", "find_jump_forward_tokens"))'
python test/registered/unit/speculative/test_gaad_planner.py -v
python test/registered/unit/speculative/test_gaad_adapter.py -v
python test/registered/unit/speculative/test_gaad_args.py -v
python test/registered/unit/speculative/test_gaad_worker.py -v
python benchmark/gaad/bench_planner.py --device cpu > "$RUNS/planner-cpu.jsonl"
python benchmark/gaad/bench_planner.py --device cuda --batch-sizes 1 8 32 \
    --model-steps 3 5 7 --widths 4 9 --iterations 200 > "$RUNS/planner-cuda.jsonl"
```

Repeat the accelerator command with `--device npu` and a separate result file
on each Ascend host. Each JSON line covers one synthetic batch configuration.
Rows use a byte vocabulary and a fixed JSON prefix with compact or flexible
whitespace. A second case corrupts the first model token. Width includes the
root and can cap a longer model prefix in this isolated sweep.

`worker_median_us` times the combined read, first jump, planning and staging
path used for host planning. Overlapped CUDA NEXTN/EAGLE uses device prefix
merging instead. Measure that path on the server. Compare the host path with `median_us.total`
on the same device. This microbenchmark excludes model execution.
`median_us` reports wall time per batch for reading model IDs, planning,
staging padded IDs and lengths, and the full round trip. Device transfers
include synchronization. CPU timings include tensor conversion only for the
transfer stages. Compilation and prefix replay are outside the timed loop.
`proposals` counts one batch. Valid IDs split into model-only and grammar IDs.
Matching grammar IDs stop at the first disagreement. Extension counts grammar
IDs past the original model width. Neither padding nor the root counts as a
proposal. Target acceptance and model throughput require separate tests.

## Check the device path before loading weights

Run the allocator test in the Linux environment and the device test on CUDA.
The last command is optional on a single-GPU rental. Repeat the device checks
on each Ascend system after the CUDA baselines.

```bash
python test/registered/unit/mem_cache/test_req_to_token_row_headroom.py -v
python test/manual/spec/test_gaad_verify.py -v
torchrun --standalone --nproc-per-node=2 test/manual/spec/test_gaad_verify.py -v
```

The allocator test injects capacities after argument resolution. The device
test uses synthetic candidates and logits, real tree construction, XGrammar
masking and greedy verification. Widths 4 and 9 include the root. The test
passes each chain's actual depth to the tree builder. It checks a full match,
first and middle mismatches, short and empty rows with matching padding, early
EOS and an unconstrained row. On CUDA it checks both the generic tree and
the fused chain builder and verifier against the same expected tokens, bonus,
draft-extend and recurrent-state indices. A partial match is followed by
another grammar traversal from the committed bonus. Compare tree masks against
the DFlash and DSpark linear-chain construction and, on CUDA, NGRAM host links.
The tie check uses synthetic scores for two Qwen3.5 vocabulary IDs, including a
higher-scoring masked token. Two ranks compare candidate IDs, valid lengths,
packed masks, target argmax, accept lengths, indices and tokens. The T1 case
stages a mixed batch through the shared EAGLE verify-input builder and checks
that a matching pad cannot extend a short row. These tests omit attention,
model execution and KV writes.

## Start one server at a time

In the server terminal, define these arrays. Keep TP, decoding settings and
whitespace policy identical within each comparison. For compact JSON, add
`--constrained-json-disable-any-whitespace` to `common` and start a new trial.

```bash
common=(--host 127.0.0.1 --port 30000 --grammar-backend xgrammar
        --random-seed 1 --disable-radix-cache --enable-metrics)
common+=(--tp-size 1 --dtype bfloat16 --context-length 2048 --max-running-requests 16
         --chunked-prefill-size 1024 --disable-decode-cuda-graph --disable-prefill-cuda-graph)
chain=(--speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4)
```

Run one of these commands, wait for readiness, then run its matching client command.
Stop the server with Ctrl+C before switching configurations.

```bash
# mtp-plain
python -m sglang.launch_server --model-path "$MTP_MODEL" --tool-call-parser qwen3_coder "${common[@]}"

# mtp
python -m sglang.launch_server --model-path "$MTP_MODEL" --tool-call-parser qwen3_coder "${common[@]}" \
  --speculative-algorithm NEXTN --speculative-draft-model-path "$MTP_MODEL" "${chain[@]}"

# eagle3-plain
python -m sglang.launch_server --model-path "$EAGLE_TARGET" --tool-call-parser qwen "${common[@]}"

# eagle3
python -m sglang.launch_server --model-path "$EAGLE_TARGET" --tool-call-parser qwen "${common[@]}" \
  --speculative-algorithm EAGLE3 --speculative-draft-model-path "$EAGLE_DRAFT" "${chain[@]}"
```

## Check tokens and measure performance

Define the client function once. It first checks 64 JSON Schema requests with
arrays, adjacent object boundaries and multilingual strings, plus 8 required
weather tool calls. The client never executes a tool. It saves the exact prompts,
server settings, raw input and output IDs, finish reasons, verify counts and
accept lengths in `greedy.json`. A failed comparison leaves that file for diagnosis.
A difference is reported at a zero-based request and token index. A missing tail
appears as `None`. Investigate baseline discrepancies before attributing changes
to the planner.

The performance pass uses only the 64 JSON requests. This fork's streaming
client detects the first token from content or reasoning text. A pure tool-call
delta would distort TTFT and TPOT. Streaming usage is requested so that the
denominator comes from completion token counts. For the eight serial tool
requests the summary reports the mean of server-side TPOT values separately,
using `1000 * (e2e_latency - first_token_latency) / (completion_tokens - 1)`
in ms. These are diagnostics from the correctness pass, including cold requests.

```bash
measure_gaad_baseline() {
    local out="$RUNS/$1" mode="$2" model="$3" concurrency
    local -a capture_args=()
    shift 3
    if [[ ${FORMAL:-0} == 1 ]]; then
        capture_args+=(--record-graphs)
    fi
    python benchmark/gaad/check_greedy.py --expect "$mode" --out "$out" "${capture_args[@]}" "$@" || return 1
    if [[ ${FORMAL:-0} == 1 ]]; then
        python benchmark/gaad/check_greedy.py --expect "$mode" --out "$out/parallel" \
            --record-graphs --concurrency 16 || return 1
    fi
    for concurrency in 1 16; do
        python -m sglang.benchmark.serving --backend sglang-oai-chat \
            --base-url http://127.0.0.1:30000 --model "$model" \
            --dataset-name openai --dataset-path "$out/json-schema.jsonl" \
            --num-prompts 64 --warmup-requests "$((concurrency > 2 ? concurrency : 2))" --disable-ignore-eos \
            --max-concurrency "$concurrency" --output-details \
            --output-file "$out/c$concurrency.jsonl" || return 1
    done
    python benchmark/gaad/summarize.py "$out"
}
```

Invoke only the line for the running server. Each plain run comes before its
speculative counterpart.

```bash
measure_gaad_baseline mtp-plain plain "$MTP_MODEL"
measure_gaad_baseline mtp mtp "$MTP_MODEL" --reference "$RUNS/mtp-plain/greedy.json"
measure_gaad_baseline eagle3-plain plain "$EAGLE_TARGET"
measure_gaad_baseline eagle3 eagle3 "$EAGLE_TARGET" --reference "$RUNS/eagle3-plain/greedy.json"
```

Require 64 completed performance requests, no request errors, positive TTFTs and
nonzero output lengths. Compare `output_throughput` (tokens/s), `request_throughput`
(requests/s), `mean_tpot_ms` and `p99_tpot_ms` at equal concurrency. Repeat with
fresh run directories and report the median of at least three trials for speed
claims. Keep results local as serving reports can contain server paths and arguments.

```bash
# Same weights, configuration and hardware for all three trials.
python benchmark/gaad/summarize.py /workspace/gaad-results/trial-{01,02,03}/mtp \
    --references /workspace/gaad-results/trial-{01,02,03}/mtp-plain
```

Pair directories in trial order. The script checks server settings, trial token
parity, response schemas, timings, token counts and errors. Each pair must match
on streaming text and usage counts in both concurrency groups. It reports median
metrics and the median of per-pair percentage changes. Without `--references`,
the report contains standalone metrics only. A length of 256
can also mean the client fell back to the requested limit without usage data.
Reject that run. Keep failed comparisons for diagnosis and exclude them from
performance claims.

## Compare mixed drafts against the same model drafter

On CUDA TP1, restart each speculative server above with `--speculative-gaad`
added to its command. Keep the same model, precision, whitespace policy,
three model steps and width four. Use the same graph-off flags for both runs.
The algorithm stays NEXTN/EAGLE or EAGLE3. Standalone
`--speculative-algorithm GAAD` uses no draft model.

```bash
# Client terminal with the corresponding mixed-draft server running
measure_gaad_baseline mtp-gaad mtp-gaad "$MTP_MODEL" --reference "$RUNS/mtp/greedy.json"
measure_gaad_baseline eagle3-gaad eagle3-gaad "$EAGLE_TARGET" --reference "$RUNS/eagle3/greedy.json"

python benchmark/gaad/summarize.py "$RUNS/mtp-gaad" --references "$RUNS/mtp"
python benchmark/gaad/summarize.py "$RUNS/eagle3-gaad" --references "$RUNS/eagle3"
```

Check a separate diagnostic launch with `--log-level debug` for
`GaaD model draft batch` records with positive `grammar` counts. This counts
forced proposals including those the model also predicted. Verification counts
alone cannot establish planner participation. Recheck greedy parity with the
plain target and investigate stream differences even if the schemas pass.

## Precision control

Run the ordinary BF16 pair first. A Qwen3.5-0.8B MTP baseline showed a mismatch
on JSON request 9, output index 28. The plain run emitted 上海 (98817), while
MTP chose Sh (1948) at a score tie. Keep the failed capture. For an independent
control, add `common+=(--enable-fp32-lm-head)` in the server terminal, use a
fresh `RUNS` directory and rerun **both** plain and speculative services. The
rest of the model stays in BF16. Never replace a failing pair with this control.
The comparator requires explicit LM head precision in both captures. Older
captures without this field remain diagnostic evidence and should be reviewed
alongside their recorded launch arguments.

## TP1 concurrency diagnostics

Use the same weights, settings and prompt order with and without
`--speculative-gaad`. Use a dedicated graph-off service for each trace.
The diagnostic launcher records only requests from `check_greedy.py`.
Do not mix a serial pass or other traffic into this service.

```bash
# Server terminal. Repeat with tag=eagle3-gaad after stopping the first server.
tag=eagle3
flag=()
if [[ $tag == *-gaad ]]; then flag+=(--speculative-gaad); fi
python benchmark/gaad/trace_tp.py serve "$RUNS/$tag-trace" "${common[@]}" \
    --model-path "$EAGLE_TARGET" --tool-call-parser qwen --speculative-algorithm EAGLE3 \
    --speculative-draft-model-path "$EAGLE_DRAFT" "${chain[@]}" "${flag[@]}"

# Client terminal. Set tag to the running server's mode.
python benchmark/gaad/check_greedy.py --expect "$tag" --concurrency 16 --out "$RUNS/$tag-diag"
python benchmark/gaad/trace_tp.py check "$RUNS/$tag-trace" "$RUNS/$tag-diag/greedy.json"

# Once both captures are available
python benchmark/gaad/trace_tp.py diff "$RUNS/eagle3-trace" "$RUNS/eagle3-diag/greedy.json" \
    "$RUNS/eagle3-gaad-trace" "$RUNS/eagle3-gaad-diag/greedy.json"
```

Use the corresponding server arguments for MTP, breadth-one NGRAM, static DFlash
or static DSpark. The comparator aligns by output token position even when
the two acceptance lengths differ. At the first divergence it shows the
retained token, candidate row, verify slot, mask digest and two highest
finite post-mask scores where available. Position zero comes from prefill.
The queue duration is per request. Mask construction and result resolution
are host wall times per batch, repeated on each row. Tracing synchronizes
device work. Exclude traces from all performance measurements.

To locate a difference shared by both speculative variants, also run
`trace_tp.py serve` on TP1 with just the target and parser, dropping all
speculative options. Use `--expect plain` in the client. Keep a separate
directory per configuration. Run `diff` first with plain as reference and
native as candidate, then with native as reference and GaaD as candidate.
At the first different token the prefixes are still identical. Compare the
mask hashes before interpreting the top two post-mask scores. The trace
cannot establish which layer produced a numerical difference.

## Formal paired measurements

Use a fresh server per configuration and trial, with metrics enabled and no
other traffic. In the client terminal set `FORMAL=1` before calling
`measure_gaad_baseline`. Collect plain, native and combined runs in each
trial directory. The additional 16-client capture saves raw token IDs and
finish reasons in `parallel/greedy.json` before timing. Each capture records
the delta of the server's decode graph and eager forward counters.

Run the graph-off configuration first. For the graph-on pair, rebuild
`common` without `--disable-decode-cuda-graph`, keeping prefill graphs off.
Use separate run roots for those pairs. Keep a third independent control
with both `--attention-backend triton` and `--enable-deterministic-inference`
if investigating numerical differences. Compare each mode only against
its matching control. Keep failed runs for diagnosis.

```bash
# Example after three independent runs for one configuration
root=/workspace/gaad-results/graph-off
mode=mtp
python benchmark/gaad/summarize.py --formal "$root"/trial-{01,02,03}/"$mode-gaad" \
    --references "$root"/trial-{01,02,03}/"$mode"
python benchmark/gaad/summarize.py --formal "$root"/trial-{01,02,03}/"$mode-gaad" \
    --references "$root"/trial-{01,02,03}/"$mode-plain"
```

Formal mode requires a mixed GaaD candidate and a native or plain control
with GaaD disabled. It checks independent request IDs, paired output IDs at both client
concurrencies, stream text and usage lengths across trials, and actual graph
use. A graph-enabled service that ran only eager batches fails this check.
The counters establish that some decode passes used graphs. They do not
establish full graph coverage. Inspect both counts before interpreting results.

## Static DFlash, static DSpark and breadth-one NGRAM

Use one supported target, matching draft checkpoint and tool parser per pair.
Set `TARGET` and `mode` in both terminals. Set `PARSER` in the server terminal
and set `DRAFT` for the block models. Use the CUDA `common` array above.

```bash
export SGLANG_RAGGED_VERIFY_MODE=static
case "$mode" in
    dflash|dspark)
        extra=(--speculative-algorithm "${mode^^}" --speculative-draft-model-path "$DRAFT") ;;
    ngram)
        extra=(--speculative-algorithm NGRAM --speculative-ngram-match-type BFS
               --speculative-ngram-min-bfs-breadth 1 --speculative-ngram-max-bfs-breadth 1
               --speculative-num-draft-tokens 4) ;;
    *) echo "Set mode to dflash, dspark or ngram" >&2; exit 1 ;;
esac
```

Let the block-model hooks infer the width from their draft checkpoints.
For an explicit width of 9, a compatible DFlash uses
`--speculative-dflash-block-size 9` and DSpark uses
`--speculative-dspark-block-size 8`. Do not pass the EAGLE `chain` array.
The current NGRAM hook excludes Ascend. Use no external NGRAM corpus and restart
the service before each trial to reset its host trie.

```bash
# Server terminal, restart between plain, native and combined runs
python -m sglang.launch_server --model-path "$TARGET" --tool-call-parser "$PARSER" "${common[@]}"
python -m sglang.launch_server --model-path "$TARGET" --tool-call-parser "$PARSER" "${common[@]}" "${extra[@]}"
python -m sglang.launch_server --model-path "$TARGET" --tool-call-parser "$PARSER" "${common[@]}" "${extra[@]}" --speculative-gaad

# Client terminal, set mode to dflash, dspark or ngram
measure_gaad_baseline "$mode-plain" plain "$TARGET"
measure_gaad_baseline "$mode" "$mode" "$TARGET" --reference "$RUNS/$mode-plain/greedy.json"
measure_gaad_baseline "$mode-gaad" "$mode-gaad" "$TARGET" --reference "$RUNS/$mode/greedy.json"
python benchmark/gaad/summarize.py "$RUNS/$mode" --references "$RUNS/$mode-plain"
python benchmark/gaad/summarize.py "$RUNS/$mode-gaad" --references "$RUNS/$mode"
```

For example, use Qwen3-4B with the `qwen` tool parser and either
`z-lab/Qwen3-4B-DFlash-b16` or `deepseek-ai/dspark_qwen3_4b_block7`.
The corresponding verification widths are 16 and 8. NGRAM uses the target
alone. Check for positive `grammar` counts in `GaaD model draft batch` or
`GaaD NGRAM draft` debug records. For NGRAM, `depth=0` and `valid>0` show
that the grammar supplied candidates on a trie miss.

## TP2 diagnostics and Ascend acceptance

Start a new trial on each of 910B and 910C. Use the matching CANN, torch-npu
and sgl-kernel-npu environment. Replace the CUDA inventory and availability
checks with the following commands and record the CANN version from the image.

```bash
mkdir -p "$RUNS"
npu-smi info > "$RUNS/npu.txt"
python -c 'import sglang, torch, torch_npu, xgrammar; print(sglang.__file__, torch.__version__, torch_npu.__version__); assert torch.npu.device_count() >= 2'
python -c 'from sgl_kernel_npu.operators.speculative import build_tree, verify_tree_greedy; from sgl_kernel_npu.operators.sampler import apply_token_bitmask'
python -m pip list | grep -Ei '^(torch|torch[-_]npu|sglang|sgl[-_]kernel[-_]npu|xgrammar|transformers) ' > "$RUNS/packages.txt"
set -eo pipefail
python test/manual/spec/test_gaad_verify.py -v 2>&1 | tee "$RUNS/verify-tp1.log"
torchrun --standalone --nproc-per-node=2 test/manual/spec/test_gaad_verify.py -v 2>&1 | tee "$RUNS/verify-tp2.log"
```

Use three draft steps as on CUDA. Test TP1 first, then TP2 on two visible
logical NPU devices. Set `TP` in both terminals. Use distinct output roots
per chip, TP size, model, graph setting and trial. Redefine `common` in the server terminal.
For CUDA TP2 diagnostics keep the original CUDA flags with TP set to 2.
First collect the plain reference with these same TP2 settings. Use the
ordinary launch commands and client function above for performance.

```bash
TP=2
common=(--host 127.0.0.1 --port 30000 --grammar-backend xgrammar --enable-metrics
        --random-seed 1 --disable-radix-cache --tp-size "$TP" --device npu
        --attention-backend ascend --dtype bfloat16 --context-length 2048
        --max-running-requests 16 --chunked-prefill-size 1024
        --disable-decode-cuda-graph --disable-prefill-cuda-graph)
chain=(--speculative-num-steps 3 --speculative-eagle-topk 1
       --speculative-num-draft-tokens 4 --speculative-attention-mode decode)
```

For a separate diagnostic run, stop the regular server. Use a fresh trace
directory. The launcher instruments the eager EAGLE accept path and spec-v2
result processor in each scheduler process. It adds no rank broadcast. Use
dense greedy verification with both graphs disabled, a dedicated server with no
other traffic, no retractions and a single prefill token per request.

```bash
# Server terminal, one model at a time. For native runs omit
# --speculative-gaad and use a separate output directory.
python benchmark/gaad/trace_tp.py serve "$RUNS/eagle3-gaad-trace" "${common[@]}" --speculative-gaad \
    --model-path "$EAGLE_TARGET" --tool-call-parser qwen --speculative-algorithm EAGLE3 \
    --speculative-draft-model-path "$EAGLE_DRAFT" "${chain[@]}"

python benchmark/gaad/trace_tp.py serve "$RUNS/mtp-gaad-trace" "${common[@]}" --speculative-gaad \
    --model-path "$MTP_MODEL" --tool-call-parser qwen3_coder --speculative-algorithm NEXTN \
    --speculative-draft-model-path "$MTP_MODEL" "${chain[@]}"
```

```bash
# Client terminal, set mode to match the diagnostic server
mode=eagle3-gaad
python benchmark/gaad/check_greedy.py --expect "$mode" --out "$RUNS/$mode-diag" \
    --expect-device npu --expect-tp-size "$TP"
python benchmark/gaad/trace_tp.py check "$RUNS/$mode-trace" "$RUNS/$mode-diag/greedy.json"
```

Repeat with `mode=mtp-gaad` on a supported checkpoint. Keep separate references if
the Ascend model or settings change. The check requires a matching request ID,
step count, root, complete candidate row, packed mask SHA-256, actual target
argmax, active accept indices, token run and grammar-retained prefix on both ranks.
It reconstructs the response through the final stop. A timeout, absent rank,
missing step or mismatch blocks acceptance. Inspect both logs on failure. The
trace synchronizes device results and checks the linear path through the bonus.
It does not compare full logits. A worker that bypasses the eager accept path or
dense sampler cannot pass this trace. Never time the traced server.

For NPU TP2, the mixed worker compares the candidate tree and live accept
path across ranks before committing a greedy grammar batch. A mismatch or
malformed linear path raises on both ranks with the first failing batch row.
The manual test injects a rank-local mismatch and a shared invalid index.
This collective is part of the runtime cost. The trace
additionally checks the mask digest and per-slot argmax. It does not
broadcast rank 0 decisions to hide discrepancies.

### Ascend graph replay

Use the ordinary untraced server with the same arguments, replacing
`python benchmark/gaad/trace_tp.py serve DIR` with
`python -m sglang.launch_server`. Keep the physical width fixed. Run
once with both graphs off, then restart without
`--disable-decode-cuda-graph` while keeping prefill graphs off. The
existing graph runner captures the model forward. CPU planning and the
TP2 consistency check stay outside that graph. Use a fresh result root.

```bash
# Client terminal. Repeat with phase=graph after restarting the server.
mode=mtp-gaad
phase=eager
out="$RUNS/$mode-$phase"
python benchmark/gaad/check_greedy.py --expect "$mode" --expect-device npu \
    --expect-tp-size "$TP" --record-graphs --out "$out"
python benchmark/gaad/check_greedy.py --expect "$mode" --expect-device npu \
    --expect-tp-size "$TP" --record-graphs --concurrency 16 --out "$out/parallel"

# After both phases
python benchmark/gaad/summarize.py --graph-pair "$RUNS/$mode-eager" "$RUNS/$mode-graph"
```

The serving metric uses the shared name `decode_cuda_graph` on both backends.
The check fails if graph replay is absent, if an eager run reports replay,
or if other captured settings or token IDs differ. Record the actual
graph and eager counts, including any fallback. For timed trials also run
the three-way comparison in **Formal paired measurements**, keeping
the NPU device, TP size, attention backend and graph setting fixed.
