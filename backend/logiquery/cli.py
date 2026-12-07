"""Command line:

    logiquery ask "question" [--trace]           answer one question
    logiquery dev                                run the 10 development questions
    logiquery bench --config names --split tune  run and score the benchmark
    logiquery score eval/runs/<run>.jsonl        re-score a saved run (no model calls)
    logiquery report                             table of all scored runs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from . import benchmark
from .agent import PRESETS, Agent, AgentAnswer, to_jsonable
from .compare import results_match
from .db import PROJECT_ROOT
from .openai_client import REASONING_EFFORTS
from .providers import create_llm
from .safe_query import run_safe_query

DEV_QUESTIONS = PROJECT_ROOT / "eval" / "dev_questions.yaml"


def make_llm(args: argparse.Namespace):
    return create_llm(args.provider, args.model, args.reasoning, args.openai_api)


def format_table(columns: list[str], rows: list[tuple], limit: int = 15) -> str:
    shown = [[str(to_jsonable(v)) for v in row] for row in rows[:limit]]
    widths = [max([len(c)] + [len(r[i]) for r in shown]) for i, c in enumerate(columns)]
    line = lambda cells: "  " + " | ".join(c.ljust(w) for c, w in zip(cells, widths))  # noqa: E731
    out = [line(columns), "  " + "-+-".join("-" * w for w in widths)] + [line(r) for r in shown]
    if len(rows) > limit:
        out.append(f"  ... {len(rows) - limit} more rows")
    return "\n".join(out)


def stats(a: AgentAnswer) -> str:
    return (f"{a.model} | {a.llm_calls} model calls, {a.sql_attempts} queries "
            f"({a.failed_queries} failed) | {a.input_tokens + a.output_tokens:,} tokens "
            f"| {a.elapsed_ms / 1000:.1f} s")


def cmd_ask(args: argparse.Namespace) -> int:
    agent = Agent(make_llm(args), PRESETS[args.config])
    a = agent.ask(args.question, question_id="cli")
    print(f"\n[{a.status}] {a.answer}\n")
    if a.result is not None and a.result.ok and a.result.columns:
        print(format_table(a.result.columns, a.result.rows) + "\n")
    if a.sql:
        print("SQL:\n  " + a.sql.strip().replace("\n", "\n  ") + "\n")
    if args.trace:
        print("Trace:")
        for step in a.trace:
            print(f"  - {step}")
        print()
    print(stats(a))
    return 0 if a.status in ("answered", "cannot_answer", "refused") else 1


def cmd_dev(args: argparse.Namespace) -> int:
    questions = yaml.safe_load(Path(args.file).read_text(encoding="utf-8"))
    if args.only:
        questions = [q for q in questions if q["id"] in args.only]
    agent = Agent(make_llm(args), PRESETS[args.config])
    passed, tokens, seconds = 0, 0, 0.0

    for q in questions:
        a = agent.ask(q["question"], question_id=q["id"])
        expected_status = q.get("expect_status", "answered")
        ok = a.status == expected_status
        detail = ""
        if ok and expected_status == "answered":
            ref = run_safe_query(q["sql"], question_id=f"{q['id']}:reference")
            got = a.result.rows if a.result is not None and a.result.ok else []
            ok = ref.ok and results_match(ref.rows, got)
            if not ok:
                detail = (f"  expected rows: {[tuple(map(to_jsonable, r)) for r in ref.rows[:5]]}\n"
                          f"  agent rows:    {[tuple(map(to_jsonable, r)) for r in got[:5]]}\n")
        passed += ok
        tokens += a.input_tokens + a.output_tokens
        seconds += a.elapsed_ms / 1000
        print(f"[{'PASS' if ok else 'FAIL'}] {q['id']} ({q.get('level', '-')}) "
              f"status={a.status} | {stats(a)}")
        print(f"  Q: {q['question']}\n  A: {a.answer}")
        if a.sql:
            print("  SQL: " + " ".join(a.sql.split()))
        print(detail)

    n = len(questions)
    print(f"Passed {passed}/{n} | {tokens:,} tokens in total | {seconds / max(n, 1):.1f} s per question on average")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    llm = make_llm(args)
    print(f"Running config {args.config!r} on the {args.split} split with {getattr(llm, 'label', llm.model)}...")
    path = benchmark.run_benchmark(llm, args.config, args.split, args.only)
    print(f"Saved {path.relative_to(benchmark.PROJECT_ROOT)}\n")
    summary = benchmark.score_run(path)
    print(benchmark.format_summary(summary))
    if args.min_accuracy is not None and (summary["accuracy"] or 0) < args.min_accuracy:
        print(f"FAIL: accuracy {summary['accuracy']}% is below the required {args.min_accuracy}%")
        return 1
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    print(benchmark.format_summary(benchmark.score_run(Path(args.run))))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print(benchmark.report_table())
    return 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="logiquery", description="Ask the LogiQuery agent questions.")
    parser.add_argument("--provider", choices=["openai", "gemini"],
                        help="LLM provider (default: LLM_PROVIDER in .env, else openai).")
    parser.add_argument("--model", help="Override the provider's default model for this run.")
    parser.add_argument("--reasoning", choices=REASONING_EFFORTS,
                        help="OpenAI reasoning effort (default: OPENAI_REASONING_EFFORT in .env, else low).")
    parser.add_argument("--openai-api", choices=["responses", "chat"],
                        help="OpenAI API (default: OPENAI_API_MODE in .env, else responses).")
    parser.add_argument("--config", choices=list(PRESETS), default="selection",
                        help="Agent configuration (ablation step). Default: selection.")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Answer one question.")
    ask.add_argument("question")
    ask.add_argument("--trace", action="store_true", help="Show every tool call.")
    ask.set_defaults(func=cmd_ask)

    dev = sub.add_parser("dev", help="Run the development questions and check the results.")
    dev.add_argument("--file", default=str(DEV_QUESTIONS))
    dev.add_argument("--only", nargs="+", metavar="ID", help="Run only these question ids.")
    dev.set_defaults(func=cmd_dev)

    bench = sub.add_parser("bench", help="Run and score the benchmark with one config.")
    bench.add_argument("--split", choices=["tune", "holdout", "all"], default="tune")
    bench.add_argument("--only", nargs="+", metavar="ID", help="Run only these question ids.")
    bench.add_argument("--min-accuracy", type=float, metavar="PCT",
                       help="Exit with an error if accuracy is below this percentage (for CI).")
    bench.set_defaults(func=cmd_bench)

    score = sub.add_parser("score", help="Re-score a saved benchmark run without calling the model.")
    score.add_argument("run", help="Path to a run .jsonl file in eval/runs.")
    score.set_defaults(func=cmd_score)

    report = sub.add_parser("report", help="Markdown table of all scored runs.")
    report.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
