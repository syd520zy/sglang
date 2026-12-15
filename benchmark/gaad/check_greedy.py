"""Capture constrained greedy token IDs and prepare the serving benchmark workload."""

import argparse
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import zip_longest
from pathlib import Path

import requests
from jsonschema import validate

ALGORITHMS = {
    "plain": (None,),
    "mtp": ("NEXTN", "EAGLE"),
    "mtp-gaad": ("NEXTN", "EAGLE"),
    "eagle3": ("EAGLE3",),
    "eagle3-gaad": ("EAGLE3",),
    "dflash": ("DFLASH",),
    "dflash-gaad": ("DFLASH",),
    "dspark": ("DSPARK",),
    "dspark-gaad": ("DSPARK",),
    "ngram": ("NGRAM",),
    "ngram-gaad": ("NGRAM",),
}
TARGET_SETTINGS = (
    "version",
    "model_path",
    "revision",
    "tokenizer_path",
    "dtype",
    "enable_fp32_lm_head",
    "device",
    "tp_size",
    "grammar_backend",
    "tool_call_parser",
    "enable_metrics",
    "random_seed",
    "disable_radix_cache",
    "disable_overlap_schedule",
    "disable_decode_cuda_graph",
    "disable_prefill_cuda_graph",
    "enable_deterministic_inference",
    "sampling_backend",
    "attention_backend",
    "page_size",
    "quantization",
    "context_length",
    "max_running_requests",
    "chunked_prefill_size",
    "constrained_json_disable_any_whitespace",
)
SPEC_SETTINGS = (
    "speculative_algorithm",
    "speculative_draft_model_path",
    "speculative_draft_model_revision",
    "speculative_attention_mode",
    "speculative_num_steps",
    "speculative_eagle_topk",
    "speculative_num_draft_tokens",
    "speculative_adaptive",
    "speculative_dflash_block_size",
    "speculative_dspark_block_size",
    "speculative_dspark_lm_head_dtype",
    "speculative_ngram_match_type",
    "speculative_ngram_min_bfs_breadth",
    "speculative_ngram_max_bfs_breadth",
    "speculative_ngram_max_trie_depth",
    "speculative_ngram_external_corpus_path",
)


def object_schema(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


WEATHER = object_schema(
    {
        "city": {"type": "string"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
    }
)
FORECAST = object_schema(
    {
        "request_id": {"type": "integer"},
        "weather_forecasts": {
            "type": "array",
            "items": WEATHER,
            "minItems": 2,
            "maxItems": 2,
        },
    }
)


def cases():
    cities = [
        "北京",
        "上海",
        "São Paulo",
        "Zürich",
        "Paris",
        "東京",
        "Lima",
        "New York",
    ]
    for i, city in enumerate(cities):
        for j, other in enumerate(cities):
            yield {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Request {len(cities) * i + j}. Return JSON for {city} in celsius "
                            f"and {other} in fahrenheit, in that order."
                        ),
                    }
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "forecast",
                        "strict": True,
                        "schema": FORECAST,
                    },
                },
            }
        yield {
            "messages": [
                {"role": "user", "content": f"Get weather in {city} in celsius."}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": WEATHER,
                        "strict": True,
                    },
                }
            ],
            "tool_choice": "required",
            "parallel_tool_calls": False,
        }


def capture(session, *, base_url, model, case):
    rid = f"gaad-check-{uuid.uuid4().hex}"
    response = session.post(
        f"{base_url}/v1/chat/completions",
        json=dict(
            case,
            model=model,
            rid=rid,
            stream=False,
            return_token_ids=True,
            return_meta_info=True,
        ),
        timeout=180,
    )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    message = choice["message"]
    if "tools" in case:
        (call,) = message["tool_calls"]
        if (
            call["function"]["name"] != "get_weather"
            or choice["finish_reason"] != "tool_calls"
        ):
            raise ValueError("Expected one completed get_weather call")
        validate(json.loads(call["function"]["arguments"]), WEATHER)
    else:
        if choice["finish_reason"] != "stop":
            raise ValueError(f"Incomplete JSON generation: {choice['finish_reason']}")
        validate(json.loads(message["content"]), FORECAST)

    if not choice.get("prompt_token_ids") or not choice.get("response_token_ids"):
        raise ValueError(
            "Missing raw token IDs. Check the server's return_token_ids support."
        )
    meta = choice["meta_info"]
    if meta["id"] != rid:
        raise ValueError(f"Request ID changed for {rid}, cannot correlate TP traces")
    return {
        "rid": rid,
        "prompt": choice["prompt_token_ids"],
        "output": choice["response_token_ids"],
        "finish": choice["finish_reason"],
        "spec_verify_ct": meta.get("spec_verify_ct", 0),
        "spec_accept_length": meta.get("spec_accept_length"),
        "first_token_latency": meta.get("first_token_latency"),
        "e2e_latency": meta.get("e2e_latency"),
        "completion_tokens": meta["completion_tokens"],
    }


def check_server(info, expect):
    if info["grammar_backend"] != "xgrammar":
        raise ValueError("Start the server with --grammar-backend xgrammar")
    if not isinstance(info.get("enable_fp32_lm_head"), bool):
        raise ValueError("Missing explicit LM head precision in server_info")
    if info["speculative_algorithm"] not in ALGORITHMS[expect]:
        raise ValueError(
            f"Unexpected speculative algorithm: {info['speculative_algorithm']}"
        )
    hybrid = expect.endswith("-gaad")
    if info.get("speculative_gaad", False) is not hybrid:
        raise ValueError(f"Unexpected --speculative-gaad setting for {expect}")
    expect = expect.removesuffix("-gaad")
    if expect == "plain":
        return
    if info["speculative_eagle_topk"] != 1:
        raise ValueError("Expected a single draft chain")
    width = info["speculative_num_draft_tokens"]
    if not isinstance(width, int) or width < 2:
        raise ValueError("Expected a root and at least one draft slot")
    if expect == "ngram":
        if info["device"].startswith("npu"):
            raise ValueError("NGRAM is unavailable on Ascend in this checkout")
        if (
            info["speculative_ngram_match_type"] != "BFS"
            or info["speculative_ngram_min_bfs_breadth"] != 1
            or info["speculative_ngram_max_bfs_breadth"] != 1
            or info.get("speculative_ngram_external_corpus_path") is not None
        ):
            raise ValueError("Use single-branch BFS without an external corpus")
        return
    if not info["speculative_draft_model_path"]:
        raise ValueError("Missing draft model")
    if expect == "mtp" and info["speculative_draft_model_path"] != info["model_path"]:
        raise ValueError(
            "The MTP baseline expects draft weights in the target checkpoint"
        )
    if expect in ("dflash", "dspark"):
        block = info.get(f"speculative_{expect}_block_size")
        if info["speculative_num_steps"] != 1:
            raise ValueError(f"{expect} requires one draft step")
        if block is not None and width != block + int(expect == "dspark"):
            raise ValueError(f"Inconsistent {expect} block size and verification width")


def check_settings(reference, candidate):
    if reference.get("concurrency", 1) != candidate.get("concurrency", 1):
        raise ValueError("Greedy client concurrency differs")
    if reference["requests"] != candidate["requests"]:
        raise ValueError("Workloads differ")
    left, right = reference["server"], candidate["server"]
    if not all(isinstance(s.get("enable_fp32_lm_head"), bool) for s in (left, right)):
        raise ValueError("Unknown LM head precision. Capture fresh paired references.")
    keys = TARGET_SETTINGS
    if left["speculative_algorithm"] is not None:
        keys += SPEC_SETTINGS
    if left.get("speculative_gaad") and not right.get("speculative_gaad"):
        raise ValueError("Use the model-only baseline as the reference")
    for key in keys:
        if left.get(key) != right.get(key):
            raise ValueError(f"Server settings differ for {key}")


def compare(reference, candidate):
    check_settings(reference, candidate)
    if not reference["requests"] or len(reference["results"]) != len(
        reference["requests"]
    ):
        raise ValueError("Incomplete reference")
    mismatches = 0
    pairs = zip(reference["results"], candidate["results"], strict=True)
    for i, (expected, actual) in enumerate(pairs):
        if expected["prompt"] != actual["prompt"]:
            raise ValueError(f"Case {i}: prompt IDs differ")
        if not expected["output"] or not actual["output"]:
            raise ValueError(f"Case {i}: missing output token IDs")
        for pos, (a, b) in enumerate(zip_longest(expected["output"], actual["output"])):
            if a != b:
                print(
                    f"Case {i}, first mismatch at token {pos}: reference={a}, actual={b}, "
                    f"rids={expected['rid']},{actual['rid']}"
                )
                mismatches += 1
                break
        else:
            if expected["finish"] != actual["finish"]:
                print(f"Case {i}: finish reasons differ")
                mismatches += 1
    print(f"Greedy mismatches: {mismatches}/{len(candidate['results'])}")
    if mismatches:
        raise SystemExit(1)


def graph_counts(session, base_url):
    from prometheus_client.parser import text_string_to_metric_families

    response = session.get(f"{base_url}/metrics", timeout=30)
    response.raise_for_status()
    counts = {"decode_cuda_graph": 0, "decode_none": 0}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            mode = sample.labels.get("mode")
            if sample.name == "sglang:cuda_graph_passes_total" and mode in counts:
                counts[mode] += int(sample.value)
    return counts


def capture_parallel(workload, *, base_url, model, concurrency):
    # requests.post opens its own session. Keep a shared Session off worker threads.
    send = partial(capture, requests, base_url=base_url, model=model)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(send, case=case) for case in workload]
        # The scheduler can reorder completions. Compare by input position.
        return [future.result() for future in futures]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--expect", choices=ALGORITHMS, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    parser.add_argument("--reference", type=Path, help="Previous run's greedy.json")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--expect-device", choices=("cuda", "npu"))
    parser.add_argument("--expect-tp-size", type=int, choices=(1, 2))
    parser.add_argument(
        "--record-graphs",
        action="store_true",
        help="Record decode graph counter deltas on an isolated server",
    )
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    base_url = args.base_url.rstrip("/")
    reference = (
        json.loads(args.reference.read_text(encoding="utf-8"))
        if args.reference
        else None
    )
    workload = [
        dict(
            case,
            temperature=0,
            max_tokens=256,
            chat_template_kwargs={"enable_thinking": False},
        )
        for case in cases()
    ]
    with requests.Session() as session:
        response = session.get(f"{base_url}/server_info", timeout=30)
        response.raise_for_status()
        info = response.json()
        check_server(info, args.expect)
        if args.expect_device and info.get("device") != args.expect_device:
            parser.error(f"Expected {args.expect_device}, got {info.get('device')}")
        if args.expect_tp_size and info.get("tp_size") != args.expect_tp_size:
            parser.error(f"Expected TP{args.expect_tp_size}, got {info.get('tp_size')}")
        if (
            info.get("max_running_requests") is not None
            and args.concurrency > info["max_running_requests"]
        ):
            parser.error("--concurrency exceeds the server's max_running_requests")
        server = {key: info.get(key) for key in TARGET_SETTINGS + SPEC_SETTINGS}
        server["speculative_gaad"] = info.get("speculative_gaad")
        run = {
            "server": server,
            "requests": workload,
            "results": [],
            "concurrency": args.concurrency,
        }
        if reference is not None:
            check_settings(reference, run)
        args.out.mkdir(parents=True, exist_ok=False)
        if args.record_graphs:
            before = graph_counts(session, base_url)
        kwargs = dict(base_url=base_url, model=info["served_model_name"])
        if args.concurrency == 1:
            results = run["results"]
            for i, case in enumerate(workload):
                print(f"Checking {i + 1}/{len(workload)}", flush=True)
                results.append(capture(session, case=case, **kwargs))
        else:
            results = run["results"] = capture_parallel(
                workload, concurrency=args.concurrency, **kwargs
            )
        if args.record_graphs:
            after = graph_counts(session, base_url)
            run["decode_passes"] = {key: after[key] - before[key] for key in before}

    (args.out / "greedy.json").write_text(json.dumps(run), encoding="utf-8")
    verified = sum(row["spec_verify_ct"] > 0 for row in results)
    print(
        f"{args.out}: {len(results)} valid outputs, {verified} with speculative verification"
    )
    if reference is not None:
        compare(reference, run)
    if server["speculative_algorithm"] and verified != len(results):
        raise SystemExit("Missing speculative verification on one or more requests")

    with (args.out / "json-schema.jsonl").open("x", encoding="utf-8") as file:
        for case in workload:
            if "response_format" in case:
                print(
                    json.dumps(dict(case, stream_options={"include_usage": True})),
                    file=file,
                )


if __name__ == "__main__":
    main()
