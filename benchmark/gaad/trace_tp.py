"""Inspect TP1 divergences or check TP2 agreement without broadcasting."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from functools import partial
from pathlib import Path


def capture_verify(batch, verify_input, mask, target, accept):
    width = verify_input.draft_token_num
    candidates = verify_input.draft_token.view(-1, width).tolist()
    masks = mask.vocab_mask.reshape(len(candidates), width, -1).cpu().numpy()
    target = target.view(-1, width).tolist()
    slots = accept.accept_index.tolist()
    children = verify_input.retrieve_next_token.reshape(-1, width).tolist()
    counts = accept.accept_lens.tolist()
    for i, req in enumerate(batch.reqs):
        if (req.rid or "").startswith("gaad-check-"):
            yield (
                req.rid,
                {
                    "candidates": candidates[i],
                    "children": children[i],
                    "mask_sha256": hashlib.sha256(masks[i].tobytes()).hexdigest(),
                    "argmax": target[i],
                    "slots": [slot - i * width for slot in slots[i][: counts[i]]],
                },
            )


def trace_scheduler(
    server_args,
    port_args,
    gpu_id,
    tp_rank,
    *args,
    directory,
    single_rank,
    plain,
    **kwargs,
):
    import time
    from unittest.mock import patch

    from sglang.srt.managers.scheduler import run_scheduler_process
    from sglang.srt.managers.scheduler_components.batch_result_processor import (
        SchedulerBatchResultProcessor,
        _get_speculative_output_stride,
    )
    from sglang.srt.sampling import grammar_mask, sampling_pipeline
    from sglang.srt.speculative import eagle_utils, eagle_worker_common

    original = SchedulerBatchResultProcessor.resolve_output_ids
    original_accept = eagle_worker_common.accept_draft_tree
    original_argmax = eagle_utils.sampling_argmax
    original_mask = sampling_pipeline.build_verify_grammar_mask
    pending = defaultdict(deque)
    steps = Counter()
    current_mask = None
    mask_us = 0

    original_sample = sampling_pipeline.SamplingPipeline.sample
    original_decode_mask = grammar_mask.build_grammar_mask

    def trace_decode_mask(*args, **kwargs):
        nonlocal current_mask
        current_mask = original_decode_mask(*args, **kwargs)
        return current_mask

    def trace_sample(pipeline, logits_output, forward_batch, **kwargs):
        nonlocal current_mask
        current_mask = None
        tokens = original_sample(pipeline, logits_output, forward_batch, **kwargs)
        rids = forward_batch.rids or []
        if not any((rid or "").startswith("gaad-check-") for rid in rids):
            return tokens
        if current_mask is None or not forward_batch.sampling_info.facts.all_greedy:
            raise RuntimeError("Plain tracing requires greedy grammar sampling")
        masks = current_mask.vocab_mask.cpu().numpy()
        scores, ids = logits_output.next_token_logits.topk(2, dim=-1)
        for rid, token, mask, top_ids, values in zip(
            rids, tokens.tolist(), masks, ids.tolist(), scores.tolist(), strict=True
        ):
            if not (rid or "").startswith("gaad-check-"):
                continue
            record = {
                "rid": rid,
                "step": steps[rid],
                "token": token,
                "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
                "top2": [
                    [idx, score]
                    for idx, score in zip(top_ids, values)
                    if math.isfinite(score)
                ],
            }
            print(json.dumps(record), file=log)
            steps[rid] += 1
        return tokens

    def trace_mask(**kwargs):
        nonlocal current_mask, mask_us
        start = time.perf_counter_ns()
        current_mask = original_mask(**kwargs)
        mask_us = (time.perf_counter_ns() - start) / 1000
        return current_mask

    # Only the eager TP1 diagnostic reads logits. An accept can span several
    # output positions, and its local slots need not be the same across runs.
    step_type = sampling_pipeline.VerifyStep
    original_adjust = step_type.adjust
    original_commit = step_type.commit
    observations = {}

    def trace_adjust(step, logits_output, **kwargs):
        nonlocal current_mask
        current_mask = None
        logits, info = original_adjust(step, logits_output, **kwargs)
        if current_mask is None or step.batch.forward_mode.is_idle():
            return logits, info
        if not info.facts.all_greedy:
            raise RuntimeError("TP1 diagnostics require greedy requests")
        drafts = step.rows.draft_tokens
        bs, width = drafts.shape
        masks = current_mask.vocab_mask.reshape(bs, width, -1).cpu().numpy()
        scores, ids = logits.reshape(bs, width, -1).topk(2, dim=-1)
        observations[id(step)] = (
            drafts.tolist(),
            masks,
            scores.tolist(),
            ids.tolist(),
            mask_us,
        )
        return logits, info

    def trace_commit(step, accept, **kwargs):
        accept = original_commit(step, accept, **kwargs)
        observation = observations.pop(id(step), None)
        if observation is None:
            return accept
        drafts, masks, scores, ids, elapsed = observation
        width = len(drafts[0])
        indices = accept.accept_rows().tolist()
        counts = accept.accept_lens.tolist()
        for i, req in enumerate(step.batch.reqs):
            if not (req.rid or "").startswith("gaad-check-"):
                continue
            slots = [idx - i * width for idx in indices[i][: counts[i]]]
            if any(slot < 0 or slot >= width for slot in slots):
                raise ValueError("Accept path crossed a request boundary")
            pending[req.rid].append(
                {
                    "candidates": drafts[i],
                    "slots": slots,
                    "batch_mask_host_us": elapsed,
                    "positions": [
                        {
                            "mask_sha256": hashlib.sha256(
                                masks[i, slot].tobytes()
                            ).hexdigest(),
                            "top2": [
                                [token, score]
                                for token, score in zip(ids[i][slot], scores[i][slot])
                                if math.isfinite(score)
                            ],
                        }
                        for slot in slots
                    ],
                }
            )
        return accept

    def trace_accept(batch, logits, sampling_info, **kwargs):
        nonlocal current_mask
        mask, current_mask = current_mask, None
        if batch.forward_mode.is_idle() or not sampling_info.facts.grammar:
            return original_accept(batch, logits, sampling_info, **kwargs)
        if mask is None:
            raise RuntimeError("No verify mask captured for the grammar batch")
        targets = []

        def trace_argmax(logits):
            target = original_argmax(logits)
            targets.append(target)
            return target

        with patch.object(eagle_utils, "sampling_argmax", trace_argmax):
            accept = original_accept(batch, logits, sampling_info, **kwargs)
        if len(targets) != 1:
            raise RuntimeError(
                "The trace requires one dense greedy target argmax per verify"
            )
        for rid, row in capture_verify(
            batch=batch,
            verify_input=kwargs["verify_input"],
            mask=mask,
            target=targets[0],
            accept=accept,
        ):
            # Overlap may launch the next verify before the CPU resolves this one.
            pending[rid].append(row)
        return accept

    def trace(processor, result, batch):
        # The sampling barrier can resolve this result before scheduler retirement.
        if (
            result.output_ids is not None
            or not batch.forward_mode.is_decode()
            or batch.spec_algorithm.is_none()
        ):
            return original(processor, result, batch)
        active = processor._rows_still_in_batch(batch)
        start = time.perf_counter_ns()
        retained = original(processor, result, batch)
        resolve_us = (time.perf_counter_ns() - start) / 1000
        stride = _get_speculative_output_stride(result)
        for i, req in enumerate(batch.reqs):
            if not (req.rid or "").startswith("gaad-check-"):
                continue
            device = pending[req.rid].popleft() if pending[req.rid] else None
            if not active[i]:
                continue
            n = result.accept_lens_cpu[i]
            if not 1 <= n <= stride:
                raise ValueError(f"Invalid accept length {n} for stride {stride}")
            start = i * stride
            steps[req.rid] += 1
            record = {
                "rid": req.rid,
                "step": steps[req.rid],
                "grammar": req.grammar is not None,
                "root": device["candidates"][0] if device else None,
                "stride": stride,
                "verify": result.next_token_ids[start : start + n].tolist(),
                "retained": retained[i],
                "device": device,
            }
            if single_rank:
                record["queue_ms"] = req.time_stats.get_queueing_time() * 1000
                record["batch_resolve_host_us"] = resolve_us
            print(json.dumps(record), file=log)
        return retained

    path = directory / f"rank{tp_rank}.jsonl"
    with (
        path.open("x", encoding="utf-8", buffering=1) as log,
        patch.object(sampling_pipeline, "build_verify_grammar_mask", trace_mask),
        ExitStack() as hooks,
        patch.object(SchedulerBatchResultProcessor, "resolve_output_ids", trace),
    ):
        if plain:
            hooks.enter_context(
                patch.object(grammar_mask, "build_grammar_mask", trace_decode_mask)
            )
            hooks.enter_context(
                patch.object(sampling_pipeline.SamplingPipeline, "sample", trace_sample)
            )
        elif single_rank:
            hooks.enter_context(patch.object(step_type, "adjust", trace_adjust))
            hooks.enter_context(patch.object(step_type, "commit", trace_commit))
        else:
            hooks.enter_context(
                patch.object(eagle_worker_common, "accept_draft_tree", trace_accept)
            )
        run_scheduler_process(server_args, port_args, gpu_id, tp_rank, *args, **kwargs)


def serve(directory, argv):
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils.process import kill_process_tree

    load_plugins()
    args = prepare_server_args(argv)
    args.resolve_once()
    cfg = resolving_view(args)
    single_rank = cfg.tp_size == 1 and cfg.device in ("cuda", "npu")
    if (cfg.nnodes, cfg.dp_size, cfg.pp_size) != (1, 1, 1) or not (
        single_rank or cfg.tp_size == 2
    ):
        raise ValueError("Use single-node CUDA or NPU TP1/TP2 with DP=PP=1")
    if not cfg.disable_decode_cuda_graph or not cfg.disable_prefill_cuda_graph:
        raise ValueError(
            "Disable prefill and decode graphs for eager verification traces"
        )
    supported = {"EAGLE", "EAGLE3", "NEXTN"}
    plain = single_rank and cfg.speculative_algorithm is None
    if single_rank and cfg.device == "cuda":
        supported.update(("DFLASH", "DSPARK", "NGRAM"))
    if not plain and (
        cfg.speculative_algorithm not in supported or cfg.speculative_eagle_topk != 1
    ):
        raise ValueError("Expected a supported linear speculative algorithm")
    from sglang.srt.entrypoints.http_server import launch_server

    directory.mkdir(parents=True, exist_ok=False)
    try:
        launch_server(
            args,
            run_scheduler_process_func=partial(
                trace_scheduler,
                directory=directory,
                single_rank=single_rank,
                plain=plain,
            ),
        )
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


def check_device(row):
    device = row.get("device")
    if not device:
        raise ValueError(
            f"Missing eager verify data for {row['rid']} step {row['step']}"
        )
    width = row["stride"]
    n = len(row["verify"])
    candidates = device["candidates"]
    if (
        len(candidates) != width
        or len(device["argmax"]) != width
        or len(device["mask_sha256"]) != 64
        or candidates[0] != row["root"]
        or device["slots"] != list(range(n))
        or device["children"][: n - 1] != list(range(1, n))
        or candidates[1:n] != row["verify"][:-1]
        or device["argmax"][:n] != row["verify"]
    ):
        raise ValueError(f"Inconsistent linear verification: {row}")


def aligned_trace(directory, run):
    """Align by emitted token offset, including the prefill token at offset zero."""
    if run["server"]["tp_size"] != 1 or not run["results"]:
        raise ValueError("Expected a nonempty TP1 capture")
    traces = defaultdict(list)
    with (directory / "rank0.jsonl").open(encoding="utf-8") as log:
        for line in log:
            row = json.loads(line)
            traces[row["rid"]].append(row)
    aligned = []
    for result in run["results"]:
        rows = traces.pop(result["rid"], [])
        if run["server"]["speculative_algorithm"] is None:
            # Overlap may have launched a trailing sample after the stop.
            n = len(result["output"])
            if (
                not n
                or len(rows) not in (n, n + 1)
                or [r["step"] for r in rows] != list(range(len(rows)))
                or [r["token"] for r in rows[:n]] != result["output"]
            ):
                raise ValueError(f"Plain trace does not reproduce {result['rid']}")
            aligned.append(rows[:n])
            continue
        if not rows or len(rows) != result["spec_verify_ct"]:
            raise ValueError(f"Missing verify steps for {result['rid']}")
        output = [rows[0]["root"]]
        positions = [{"step": 0, "token": output[0]}]
        for i, row in enumerate(rows, 1):
            data = row["device"]
            retained = row["retained"]
            if (
                not data
                or row["step"] != i
                or not retained
                or row["root"] != output[-1]
                or row["verify"][: len(retained)] != retained
                or len(data["slots"]) != len(row["verify"])
                or len(data["positions"]) != len(row["verify"])
            ):
                raise ValueError(
                    f"Incomplete verify trace for {result['rid']} step {i}"
                )
            for j, token in enumerate(retained):
                positions.append(
                    dict(
                        data["positions"][j],
                        step=i,
                        token=token,
                        slot=data["slots"][j],
                        candidates=data["candidates"],
                        batch_mask_host_us=data["batch_mask_host_us"],
                        queue_ms=row["queue_ms"],
                        batch_resolve_host_us=row["batch_resolve_host_us"],
                    )
                )
            output.extend(retained)
        n = len(result["output"])
        if (
            n <= len(output) - len(rows[-1]["retained"])
            or output[:n] != result["output"]
        ):
            raise ValueError(f"Trace does not reproduce {result['rid']}")
        aligned.append(positions[:n])
    if traces:
        raise ValueError("Unexpected request IDs in the diagnostic run")
    return aligned


def diff(directory, reference, other_directory, candidate):
    from itertools import zip_longest

    from check_greedy import check_settings

    left, right = [
        json.loads(p.read_text(encoding="utf-8")) for p in (reference, candidate)
    ]
    check_settings(left, right)
    if len(left["requests"]) != len(left["results"]):
        raise ValueError("Incomplete reference")
    pairs = zip(
        aligned_trace(directory, left),
        aligned_trace(other_directory, right),
        strict=True,
    )
    mismatches = 0
    for i, (a, b) in enumerate(pairs):
        x, y = left["results"][i], right["results"][i]
        if x["prompt"] != y["prompt"]:
            raise ValueError(f"Case {i}: prompt IDs differ")
        for pos, (u, v) in enumerate(zip_longest(a, b)):
            if u is None or v is None or u["token"] != v["token"]:
                print(json.dumps(dict(case=i, offset=pos, reference=u, candidate=v)))
                mismatches += 1
                break
        else:
            if x["finish"] != y["finish"]:
                print(f"Case {i}: finish reasons differ")
                mismatches += 1
    print(f"TP1 mismatches: {mismatches}/{len(left['results'])}")
    if mismatches:
        raise SystemExit(1)


def check(directory, greedy):
    run = json.loads(greedy.read_text(encoding="utf-8"))
    server = run["server"]
    if server["tp_size"] == 1:
        aligned = aligned_trace(directory, run)
        print(f"Reconstructed {len(aligned)} TP1 responses")
        return
    if server["tp_size"] != 2 or not run["results"]:
        raise ValueError("Expected a nonempty TP2 run")
    if (
        server["speculative_algorithm"] not in ("EAGLE", "NEXTN", "EAGLE3")
        or server["speculative_eagle_topk"] != 1
    ):
        raise ValueError("Expected a linear MTP or EAGLE3 trace")
    rids = {row["rid"] for row in run["results"]}
    if len(rids) != len(run["results"]) or len(rids) != len(run["requests"]):
        raise ValueError("Missing results or duplicate request IDs")
    traces = []
    for rank in range(2):
        by_request = defaultdict(list)
        with (directory / f"rank{rank}.jsonl").open(encoding="utf-8") as log:
            for line in log:
                row = json.loads(line)
                by_request[row["rid"]].append(row)
        if set(by_request) != rids:
            raise ValueError(f"rank{rank}: request IDs differ from greedy capture")
        traces.append(by_request)

    total = 0
    for result in run["results"]:
        rid, count = result["rid"], result["spec_verify_ct"]
        left, right = (trace[rid] for trace in traces)
        if count <= 0 or len(left) != count or len(right) != count:
            raise ValueError(
                f"{rid}: expected {count} steps, got {len(left)} and {len(right)}"
            )
        output = [left[0]["root"]]
        for step, (a, b) in enumerate(zip(left, right), start=1):
            if a != b:
                raise ValueError(f"{rid} step {step}: rank0={a}, rank1={b}")
            if (
                a["step"] != step
                or not a["grammar"]
                or not a["retained"]
                or a["root"] != output[-1]
                or not 1 <= len(a["verify"]) <= a["stride"]
                or any(token < 0 for token in a["verify"])
            ):
                raise ValueError(f"Invalid grammar trace: {a}")
            if a["verify"][: len(a["retained"])] != a["retained"]:
                raise ValueError(f"Retained tokens are not a prefix: {a}")
            check_device(a)
            output.extend(a["retained"])
        # The public response may stop partway through the last accepted run.
        emitted = result["output"]
        if (
            len(emitted) <= len(output) - len(left[-1]["retained"])
            or output[: len(emitted)] != emitted
        ):
            raise ValueError(f"{rid}: retained tokens disagree with the response")
        total += count
    print(f"TP2 ranks match on {len(run['results'])} requests and {total} verify steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("serve", "check", "diff"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    if options.action == "serve":
        serve(options.directory, options.args)
    elif options.action == "diff" and len(options.args) == 3:
        diff(options.directory, *map(Path, options.args))
    elif options.action == "check" and len(options.args) == 1:
        check(options.directory, Path(options.args[0]))
    else:
        parser.error("use check DIR GREEDY or diff DIR GREEDY OTHER_DIR OTHER_GREEDY")
