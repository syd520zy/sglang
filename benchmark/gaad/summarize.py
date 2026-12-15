"""Validate serving reports against the greedy workload before comparing trials."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from check_greedy import compare
from jsonschema import validate

METRICS = ("output_throughput", "request_throughput", "mean_tpot_ms", "p99_tpot_ms")


def serving_report(path, run, concurrency):
    report = json.loads(path.read_text(encoding="utf-8"))
    requests = [case for case in run["requests"] if "response_format" in case]
    if report["max_concurrency"] != concurrency or report["completed"] != len(requests):
        raise ValueError(f"{path}: wrong concurrency or incomplete workload")
    if report["backend"] != "sglang-oai-chat" or report["dataset_name"] != "openai":
        raise ValueError(f"{path}: unexpected backend or dataset")
    for key, value in run["server"].items():
        if report["server_info"].get(key) != value:
            raise ValueError(f"{path}: server changed since greedy check ({key})")
    rows = zip(
        requests,
        report["ttfts"],
        report["output_lens"],
        report["errors"],
        report["generated_texts"],
        strict=True,
    )
    for i, (case, ttft, length, error, text) in enumerate(rows):
        if error or not 0 < ttft < math.inf or not 1 < length < case["max_tokens"]:
            raise ValueError(
                f"{path}: invalid timing, truncated output or missing usage at row {i}"
            )
        validate(json.loads(text), case["response_format"]["json_schema"]["schema"])
    if not all(0 < report[key] < math.inf for key in METRICS):
        raise ValueError(f"{path}: invalid throughput or TPOT")
    if sum(report["output_lens"]) != report["total_output_tokens"]:
        raise ValueError(f"{path}: completion counts disagree with total output")
    return report


def check_streams(reference, candidate, path):
    differences = []
    for key in ("generated_texts", "output_lens"):
        pairs = zip(reference[key], candidate[key], strict=True)
        diffs = [i for i, (left, right) in enumerate(pairs) if left != right]
        if diffs:
            differences.append(f"{key} differ at rows {diffs}")
    if differences:
        raise ValueError(f"{path}: streaming " + ", ".join(differences))


def load_run(path):
    run = json.loads((path / "greedy.json").read_text(encoding="utf-8"))
    if (path / "PARITY-FAILED.txt").exists():
        raise ValueError(f"{path}: diagnostic run with failed token parity")
    if not isinstance(run["server"].get("enable_fp32_lm_head"), bool):
        raise ValueError(f"{path}: missing LM head precision, collect fresh data")
    speculative = run["server"]["speculative_algorithm"] is not None
    tool_tpots = []
    workload = []
    for case, result in zip(run["requests"], run["results"], strict=True):
        if speculative != (result["spec_verify_ct"] > 0):
            raise ValueError(f"{path}: unexpected speculative verification count")
        if "tools" in case:
            first, end = result["first_token_latency"], result["e2e_latency"]
            n = result["completion_tokens"]
            if first is None or end is None or not 0 < first < end < math.inf or n <= 1:
                raise ValueError(f"{path}: missing tool timing, check --enable-metrics")
            tool_tpots.append(1000 * (end - first) / (n - 1))
        else:
            workload.append(dict(case, stream_options={"include_usage": True}))
    lines = (path / "json-schema.jsonl").read_text(encoding="utf-8").splitlines()
    if (
        len(tool_tpots) != 8
        or len(workload) != 64
        or list(map(json.loads, lines)) != workload
    ):
        raise ValueError(f"{path}: incomplete or different benchmark workload")
    print(
        f"{path}: {len(tool_tpots)} serial tool calls, server mean TPOT {mean(tool_tpots):.3f} ms"
    )
    return run


def load_parallel(path, serial, seen):
    """Verify that each timed run has its own matching concurrent ID capture."""
    parallel = json.loads(
        (path / "parallel" / "greedy.json").read_text(encoding="utf-8")
    )
    if serial.get("concurrency", 1) != 1 or parallel.get("concurrency") != 16:
        raise ValueError(f"{path}: expected serial and concurrency-16 captures")
    if not isinstance(serial["server"].get("enable_deterministic_inference"), bool):
        raise ValueError(f"{path}: missing deterministic inference setting")
    if (
        serial["server"] != parallel["server"]
        or serial["requests"] != parallel["requests"]
    ):
        raise ValueError(f"{path}: parallel server settings or workload changed")
    for run in (serial, parallel):
        counts = run.get("decode_passes", {})
        graphs = counts.get("decode_cuda_graph", -1)
        eager = counts.get("decode_none", -1)
        if min(graphs, eager) < 0 or graphs + eager == 0:
            raise ValueError(f"{path}: missing or reset decode counters")
        disabled = run["server"].get("disable_decode_cuda_graph")
        if not isinstance(disabled, bool) or (graphs > 0) == disabled:
            raise ValueError(
                f"{path}: observed graph use disagrees with requested mode"
            )
        if len(run["results"]) != len(run["requests"]):
            raise ValueError(f"{path}: incomplete greedy capture")
        for row in run["results"]:
            if not row["rid"] or row["rid"] in seen:
                raise ValueError(f"{path}: missing or repeated request ID")
            seen.add(row["rid"])
            if (row["spec_verify_ct"] > 0) != bool(
                run["server"]["speculative_algorithm"]
            ):
                raise ValueError(f"{path}: unexpected speculative verification count")
    return parallel


def check_graph_pair(eager_path, graph_path):
    """Check output parity and observed replay on one worker configuration."""
    seen = set()
    captures = []
    for path, disabled in ((eager_path, True), (graph_path, False)):
        run = load_run(path)
        if run["server"].get("disable_decode_cuda_graph") is not disabled:
            raise ValueError(f"{path}: expected eager first, then graph")
        parallel = load_parallel(path, run, seen)
        captures.append((run, parallel))
    for eager, graph in zip(*captures, strict=True):
        settings = dict(graph["server"], disable_decode_cuda_graph=True)
        if settings != eager["server"]:
            raise ValueError("Only the decode graph setting may change")
        compare(eager, dict(graph, server=settings))
        print(
            f"Concurrency {graph['concurrency']} decode passes: {graph['decode_passes']}"
        )


def summarize(paths, references=None, *, formal=False):
    if formal and (len(paths) < 3 or not references):
        raise ValueError("Formal comparison requires at least three paired trials")
    if references and len(references) != len(paths):
        raise ValueError("Provide one reference directory per candidate trial")
    all_paths = paths + (references or [])
    if len({path.resolve() for path in all_paths}) != len(all_paths):
        raise ValueError("Each trial needs a distinct directory")
    reference = None
    baseline = None
    first_parallel = None
    seen = set()
    first_streams = {}
    trials = {1: [], 16: []}
    changes = {1: [], 16: []}
    for index, path in enumerate(paths):
        run = load_run(path)
        if reference is None:
            reference = run
        else:
            if run["server"] != reference["server"]:
                raise ValueError(
                    f"{path}: different configuration, summarize separately"
                )
            compare(reference, run)
        if references:
            base = references[index]
            paired = load_run(base)
            if formal and (
                run["server"].get("speculative_gaad") is not True
                or paired["server"].get("speculative_gaad") is not False
            ):
                raise ValueError(
                    "Formal trials require GaaD enabled only on the candidate"
                )
            if baseline is not None and paired["server"] != baseline["server"]:
                raise ValueError(f"{base}: reference configuration changed")
            baseline = paired
            compare(paired, run)
            if formal:
                parallel = load_parallel(path, run, seen)
                control_parallel = load_parallel(base, paired, seen)
                compare(control_parallel, parallel)
                if first_parallel is not None:
                    compare(first_parallel, parallel)
                first_parallel = parallel
        for concurrency, values in trials.items():
            filename = f"c{concurrency}.jsonl"
            report = serving_report(path / filename, run, concurrency)
            if formal:
                first = first_streams.setdefault(concurrency, report)
                if index:
                    check_streams(first, report, path / filename)
            if references:
                control = serving_report(base / filename, paired, concurrency)
                check_streams(control, report, path / filename)
                changes[concurrency].append(
                    [100 * (report[key] / control[key] - 1) for key in METRICS]
                )
            values.append([report[key] for key in METRICS])
    print(
        "Paired greedy and stream checks passed"
        if references
        else "Unpaired metrics only"
    )
    print(f"JSON Schema, median of {len(paths)} trial(s)")
    print("concurrency", *METRICS, sep="\t")
    for concurrency, values in trials.items():
        print(concurrency, *(f"{median(col):.3f}" for col in zip(*values)), sep="\t")
        if references:
            deltas = zip(*changes[concurrency])
            print("change", *(f"{median(col):+.2f}%" for col in deltas), sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--references", nargs="+", type=Path)
    parser.add_argument(
        "--graph-pair",
        action="store_true",
        help="Check eager and graph capture directories in that order",
    )
    parser.add_argument(
        "--formal",
        action="store_true",
        help="Require three or more paired trials and concurrent ID captures",
    )
    args = parser.parse_args()
    if args.graph_pair:
        if len(args.paths) != 2 or args.references or args.formal:
            parser.error("use --graph-pair EAGER_DIR GRAPH_DIR")
        check_graph_pair(*args.paths)
    else:
        summarize(args.paths, args.references, formal=args.formal)
