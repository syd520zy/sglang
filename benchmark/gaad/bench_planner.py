"""Time linear draft transfer and planning on synthetic byte-token JSON rows."""

import argparse
import itertools
import json
from statistics import median
from time import perf_counter_ns

import torch
from xgrammar import GrammarCompiler, GrammarMatcher, TokenizerInfo

from sglang.srt.speculative.gaad_adapter import (
    plan_draft_rows,
    plan_linear_drafts,
    read_model_drafts,
)

VOCAB_SIZE = 256
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
    "required": ["city", "unit"],
    "additionalProperties": False,
}
SUFFIX = b',"unit":"Celsius"}'


def proposal_counts(plan, drafts):
    valid = grammar = shared = extended = conflicts = 0
    for row, draft in zip(plan.rows, drafts, strict=True):
        valid += len(row.token_ids)
        grammar += sum(row.from_grammar)
        extended += sum(row.from_grammar[len(draft) :])
        for token, forced, model in zip(row.token_ids, row.from_grammar, draft):
            if token != model:
                conflicts += 1
                break
            shared += int(forced)
    return dict(
        valid=valid,
        model_only=valid - grammar,
        grammar=grammar,
        matching_grammar_prefix=shared,
        grammar_beyond_model_width=extended,
        conflicting_rows=conflicts,
        padding=len(plan.rows) * (plan.width - 1) - valid,
    )


def measure(args, device, ctx, batch, steps, width, conflict):
    matchers = [GrammarMatcher(ctx) for _ in range(batch)]
    for matcher in matchers:
        for token in b'{"city":"Paris"':
            if not matcher.accept_token(token):
                raise RuntimeError("Unexpected JSON prefix rejection")
    model = list(SUFFIX[:steps])
    if conflict:
        model[0] = ord("!")
    tokens = torch.tensor([model] * batch, dtype=torch.int64, device=device)
    remaining = [width] * batch
    backend = torch.get_device_module(device) if device.type != "cpu" else None
    if backend:
        backend.synchronize()
    samples = []
    for i in range(args.warmup + args.iterations):
        start = perf_counter_ns()
        drafts = read_model_drafts(tokens)
        read = perf_counter_ns()
        plan = plan_draft_rows(
            model_drafts=drafts,
            matchers=matchers,
            remaining_tokens=remaining,
            vocab_size=VOCAB_SIZE,
            width=width,
        )
        planned = perf_counter_ns()
        staged = plan.stage(device=device)
        if backend:
            backend.synchronize()
        end = perf_counter_ns()
        if i >= args.warmup:
            samples.append((read - start, planned - read, end - planned, end - start))
        del staged
        if i + 1 == args.warmup + args.iterations:
            counts = proposal_counts(plan, drafts)
        del drafts, plan
    names = ("read", "plan", "stage", "total")
    # The phase breakdown above deliberately serializes the copy and planner.
    # Also measure the worker path, including the initial jump during D2H.
    worker_samples = []
    for i in range(args.warmup + args.iterations):
        start = perf_counter_ns()
        worker_plan = plan_linear_drafts(
            draft_tokens=tokens,
            matchers=matchers,
            remaining_tokens=remaining,
            vocab_size=VOCAB_SIZE,
            width=width,
            topk=1,
            all_greedy=True,
        )
        staged = worker_plan.stage(device=device)
        if backend:
            backend.synchronize()
        if i >= args.warmup:
            worker_samples.append(perf_counter_ns() - start)
        del staged
    if proposal_counts(worker_plan, [model] * batch) != counts:
        raise ValueError("Worker path changed grammar proposals")
    return {
        "worker_median_us": median(worker_samples) / 1000,
        "median_us": {
            name: median(times) / 1000
            for name, times in zip(names, zip(*samples), strict=True)
        },
        "proposals": counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "npu"), default="cpu")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--model-steps", type=int, nargs="+", default=[3])
    parser.add_argument("--widths", type=int, nargs="+", default=[4, 9])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if (
        args.warmup < 0
        or min(args.iterations, *args.batch_sizes, *args.model_steps) < 1
    ):
        parser.error(
            "Use nonnegative warmup and positive iterations, batch sizes and model steps"
        )
    if max(args.model_steps) > len(SUFFIX) or min(args.widths) < 2:
        parser.error(f"Use at most {len(SUFFIX)} model steps and width >= 2")
    device = torch.device(args.device)
    compiler = GrammarCompiler(
        TokenizerInfo([bytes([i]) for i in range(VOCAB_SIZE)], stop_token_ids=127),
        max_threads=1,
    )
    for whitespace in (False, True):
        ctx = compiler.compile_json_schema(
            SCHEMA, any_whitespace=whitespace, separators=(",", ":")
        )
        for batch, steps, width, conflict in itertools.product(
            args.batch_sizes, args.model_steps, args.widths, (False, True)
        ):
            result = measure(args, device, ctx, batch, steps, width, conflict)
            print(
                json.dumps(
                    dict(
                        device=args.device,
                        batch_size=batch,
                        model_steps=steps,
                        width=width,
                        any_whitespace=whitespace,
                        corrupt_first_token=conflict,
                        iterations=args.iterations,
                        warmup=args.warmup,
                        **result,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
