"""Write the training data: python -m finetune.build

For each template, draw questions at random and keep only those that pass every check:
the SQL gets through the app's own safety validator, runs as the read-only role, returns a
sensible result, supports every figure in the answer, and is not a copy of a benchmark question.
The same seed always gives the same files.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from random import Random
from typing import Any

os.environ.setdefault("LOGIQUERY_LOG_PATH", str(Path(tempfile.gettempdir()) / "logiquery-finetune-queries.jsonl"))

from logiquery.agent import PRESETS, _preview, build_system_prompt, to_jsonable, tools_for  # noqa: E402
from logiquery.safe_query import QueryResult, run_safe_query  # noqa: E402
from logiquery.schema_docs import load_column_types  # noqa: E402
from logiquery.wording import unsupported_numbers  # noqa: E402

from .leakcheck import LeakChecker  # noqa: E402
from .parts import CITIES, HAULIERS, STATES  # noqa: E402
from .templates import TEMPLATES, Draft, Template  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
CONFIG = PRESETS["self_repair"]  # the whole data dictionary is in the prompt, so no lookup step
SEED = 20261222
REPAIR_SHARE = 0.06
NAMES = frozenset(w.lower() for n in [*HAULIERS, *HAULIERS.values(), *CITIES, *STATES] for w in n.split()) - {
    "transport", "services", "logistics", "carriers", "movers", "lines", "goods", "freight", "express", "co"}


@lru_cache(maxsize=None)
def run(sql: str) -> QueryResult:
    return run_safe_query(sql, question_id="finetune")


def rows_of(sql: str) -> list[tuple]:
    result = run(sql)
    if not result.ok:
        raise RuntimeError(f"Reference query failed: {result.error}\n{sql}")
    return result.rows


def sensible(result: QueryResult, empty_ok: bool) -> str | None:
    """Why a result should not be taught, or None."""
    if not result.rows:
        return None if empty_ok else "no rows"
    if result.truncated or result.row_count > 200:
        return "too many rows"
    for i, column in enumerate(result.columns):
        values = [to_jsonable(row[i]) for row in result.rows]
        if all(v is None for v in values):
            return f"{column} is all NULL"
        numbers = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if column.endswith("_pct") and column != "peak_pct" and any(not 0 <= v <= 100 for v in numbers):
            return f"{column} is outside 0-100"
        if column not in ("change",) and any(v < 0 for v in numbers):
            return f"{column} is negative"
    return None


def _broken(sql: str, r: Random) -> tuple[str, QueryResult] | None:
    """A version of the query with a realistic mistake, and the real error it causes."""
    swaps = [("o.weight_tonnes", "s.weight_tonnes"), ("o.promised_delivery_date", "s.promised_delivery_date"),
             ("r.distance_km", "s.distance_km"), ("r.destination_region", "c.zone"), ("t.name", "t.transporter_name"),
             ("dc.name", "dc.dc_name"), (")::numeric, 2)", "), 2)"), ("s.freight_cost_inr", "s.freight_cost"),
             ("o.quantity_units", "o.quantity"), ("JOIN orders o USING (order_id)\n", "")]
    usable = [(a, b) for a, b in swaps if a in sql]
    if not usable:
        return None
    a, b = r.choice(usable)
    bad = sql.replace(a, b)
    result = run(bad)
    return None if result.ok else (bad, result)


def example(t: Template, d: Draft, answer: str, r: Random) -> dict[str, Any]:
    """One conversation in exactly the format the agent uses at run time."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": d.question}]

    def call(name: str, args: dict[str, Any], learn: bool = True) -> None:
        messages.append({"role": "assistant", "content": "", "learn": learn,
                         "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]})

    if d.sql:
        if d.status == "answered" and r.random() < REPAIR_SHARE and (bad := _broken(d.sql, r)):
            call("run_sql", {"sql": bad[0]}, learn=False)  # shown as context; the mistake itself is not taught
            messages.append({"role": "tool", "content": json.dumps(
                {"error": bad[1].error, "attempts_left": CONFIG.max_failed_queries - 1}, default=str)})
        call("run_sql", {"sql": d.sql})
        messages.append({"role": "tool", "content": json.dumps(_preview(run(d.sql)), default=str)})
    call("final_answer", {"status": d.status, "answer": answer})
    return {"template": t.name, "messages": messages}


def fill(t: Template, target: int, checker: LeakChecker) -> tuple[list[dict[str, Any]], Counter[str]]:
    r = Random(f"{SEED}:{t.name}")
    kept: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    seen: set[str] = set()
    for _ in range(target * 25):
        if len(kept) >= target:
            break
        d = t.make(r)
        key = d.question.lower()
        if key in seen:
            continue
        seen.add(key)
        rows: list[tuple] = []
        if d.sql:
            result = run(d.sql)
            if not result.ok:
                raise RuntimeError(f"{t.name}: {result.error}\n{d.sql}")  # a template bug, never skipped quietly
            if why := sensible(result, d.empty_ok):
                dropped[why.split(" is ")[-1]] += 1
                continue
            rows = result.rows
        answer = d.answer(rows) if callable(d.answer) else d.answer
        if not answer:
            dropped["no clear answer"] += 1
            continue
        if d.sql and d.status == "answered" and (bad := unsupported_numbers(d.question, answer, rows)):
            raise RuntimeError(f"{t.name}: answer has figures the query did not return: {bad}\n{answer}\n{d.sql}\n{rows[:5]}")
        if why := checker.problem(d.question, d.sql, rows):
            dropped[f"leak, {why}"] += 1
            continue
        kept.append(example(t, d, answer, r))
    return kept, dropped


def build(scale: float = 1.0, log: Callable[[str], None] = print) -> dict[str, list[dict[str, Any]]]:
    checker = LeakChecker.load(rows_of, NAMES)
    sets: dict[str, list[dict[str, Any]]] = {"train": [], "valid": []}
    drops: Counter[str] = Counter()
    with ThreadPoolExecutor(4) as pool:
        jobs = [(t, pool.submit(fill, t, max(1, round(t.count * scale)), checker)) for t in TEMPLATES]
        for t, job in jobs:
            kept, dropped = job.result()
            sets["valid" if t.valid else "train"] += kept
            drops += dropped
            note = f"  SHORT of {round(t.count * scale)}" if len(kept) < round(t.count * scale) else ""
            leaks = sum(n for why, n in dropped.items() if why.startswith("leak"))
            log(f"{t.name:24}{len(kept):4} kept {sum(dropped.values()):4} dropped ({leaks} leaks){note}")
    log("\nDropped, by reason:")
    for why, n in drops.most_common(25):
        log(f"  {n:4}  {why}")
    # A few validation questions of familiar kinds too, so both sorts of progress are visible.
    r = Random(SEED)
    r.shuffle(sets["train"])
    sets["valid_seen"], sets["train"] = sets["train"][:60], sets["train"][60:]
    return sets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=1.15, help="Multiplies every template's target; 0.1 for a quick look.")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    sets = build(args.scale)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, examples in sets.items():
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in examples)
    prompt = {"system": build_system_prompt(CONFIG, load_column_types),
              "tools": [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                          "parameters": t.parameters}} for t in tools_for(CONFIG)]}
    (args.out / "prompt.json").write_text(json.dumps(prompt, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print({k: len(v) for k, v in sets.items()}, datetime.now(timezone.utc).isoformat(timespec="seconds"))


if __name__ == "__main__":
    main()
