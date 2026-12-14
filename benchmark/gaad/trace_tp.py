"""Check two scheduler ranks offline without broadcasting or changing their decisions."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict, deque
from functools import partial
from pathlib import Path


def capture_verify(batch, verify_input, mask, target, accept):
    width = verify_input.draft_token_num
    candidates = verify_input.draft_token.view(-1, width).tolist()
    masks = mask.vocab_mask.reshape(len(candidates), width, -1).cpu().numpy()
    target = target.view(-1, width).tolist()
    slots = accept.accept_index.tolist()
    counts = accept.accept_lens.tolist()
    for i, req in enumerate(batch.reqs):
        if (req.rid or "").startswith("gaad-check-"):
            yield (
                req.rid,
                {
                    "candidates": candidates[i],
                    "mask_sha256": hashlib.sha256(masks[i].tobytes()).hexdigest(),
                    "argmax": target[i],
                    "slots": [slot - i * width for slot in slots[i][: counts[i]]],
                },
            )


def trace_scheduler(
    server_args, port_args, gpu_id, tp_rank, *args, directory, **kwargs
):
    from unittest.mock import patch

    from sglang.srt.managers.scheduler import run_scheduler_process
    from sglang.srt.managers.scheduler_components.batch_result_processor import (
        SchedulerBatchResultProcessor,
        _get_speculative_output_stride,
    )
    from sglang.srt.sampling import sampling_pipeline
    from sglang.srt.speculative import eagle_utils, eagle_worker_common

    original = SchedulerBatchResultProcessor.resolve_output_ids
    original_accept = eagle_worker_common.accept_draft_tree
    original_argmax = eagle_utils.sampling_argmax
    original_mask = sampling_pipeline.build_verify_grammar_mask
    pending = defaultdict(deque)
    steps = Counter()
    current_mask = None

    def trace_mask(**kwargs):
        nonlocal current_mask
        current_mask = original_mask(**kwargs)
        return current_mask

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
        retained = original(processor, result, batch)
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
            print(json.dumps(record), file=log)
        return retained

    path = directory / f"rank{tp_rank}.jsonl"
    with (
        path.open("x", encoding="utf-8", buffering=1) as log,
        patch.object(sampling_pipeline, "build_verify_grammar_mask", trace_mask),
        patch.object(eagle_worker_common, "accept_draft_tree", trace_accept),
        patch.object(SchedulerBatchResultProcessor, "resolve_output_ids", trace),
    ):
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
    if (cfg.nnodes, cfg.tp_size, cfg.dp_size, cfg.pp_size) != (1, 2, 1, 1):
        raise ValueError("Use single-node TP2 with DP=PP=1")
    if not cfg.disable_decode_cuda_graph or not cfg.disable_prefill_cuda_graph:
        raise ValueError(
            "Disable prefill and decode graphs for eager verification traces"
        )
    if (
        cfg.speculative_algorithm not in ("EAGLE", "EAGLE3", "NEXTN")
        or cfg.speculative_eagle_topk != 1
    ):
        raise ValueError("Expected linear MTP or EAGLE3")
    from sglang.srt.entrypoints.http_server import launch_server

    directory.mkdir(parents=True, exist_ok=False)
    try:
        launch_server(
            args,
            run_scheduler_process_func=partial(trace_scheduler, directory=directory),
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
        or candidates[1:n] != row["verify"][:-1]
        or device["argmax"][:n] != row["verify"]
    ):
        raise ValueError(f"Inconsistent linear verification: {row}")


def check(directory, greedy):
    run = json.loads(greedy.read_text(encoding="utf-8"))
    server = run["server"]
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
    parser.add_argument("action", choices=("serve", "check"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    if options.action == "serve":
        serve(options.directory, options.args)
    elif len(options.args) == 1:
        check(options.directory, Path(options.args[0]))
    else:
        parser.error("check requires the path to greedy.json")
