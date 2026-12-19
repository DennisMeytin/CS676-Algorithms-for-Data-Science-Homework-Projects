"""Score the retriever on the test questions in eval/questions.json.

For each question, the test set lists the source pages (document titles) that contain the answer.
A question counts as a hit at k if any of those pages is among the top k retrieved passages.

Metrics:
- Hit@3: right page in the top 3 (what search.py shows).
- Hit@6: right page in the top 6 (what answer.py gives Claude).
- MRR: mean reciprocal rank of the first right page (1 = always first, 0 = never in the top 6).
Off-topic questions have no right page and are not scored here; Claude handles them.

Usage:
    python src/evaluate.py                    # compare all retrievers, summary table
    python src/evaluate.py --method hybrid    # one retriever, one line per question
    python src/evaluate.py --method embed --misses
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

from search import METHODS, load_index, search

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval" / "questions.json"
K = 6
# Time-based questions depend on today's date (which events are running, which patch is newest). The
# expected answers were written on this date, so it is fixed here to keep results reproducible.
EVAL_DATE = "2026-12-06"


def first_hit_rank(results: list[tuple[float, dict]], expected: list[str]) -> int | None:
    for rank, (_, c) in enumerate(results, 1):
        if c["title"] in expected:
            return rank
    return None


def run(index: dict, questions: list[dict], method: str) -> list[tuple[dict, int | None, list]]:
    """(question, rank of first right page or None, results) for every answerable question."""
    out = []
    for q in questions:
        if q["expected"]:
            results = search(index, q["question"], k=K, method=method, today=EVAL_DATE)
            out.append((q, first_hit_rank(results, q["expected"]), results))
    return out


def scores(ranks: list[int | None]) -> tuple[int, int, float]:
    hit3 = sum(1 for r in ranks if r and r <= 3)
    hit6 = sum(1 for r in ranks if r)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    return hit3, hit6, mrr


def by_type(rows) -> dict[str, list]:
    groups = defaultdict(list)
    for q, rank, _ in rows:
        groups["ALL"].append(rank)
        groups[q["type"]].append(rank)
    return groups


def compare(index: dict, questions: list[dict]) -> None:
    results = {m: by_type(run(index, questions, m)) for m in METHODS}
    types = ["ALL"] + sorted(t for t in results[METHODS[0]] if t != "ALL")
    print(f"{'type':10}{'n':>4}  " + "  ".join(f"{m + ' Hit@3/Hit@6/MRR':>28}" for m in METHODS))
    for t in types:
        n = len(results[METHODS[0]][t])
        cells = []
        for m in METHODS:
            h3, h6, mrr = scores(results[m][t])
            cells.append(f"{h3:>13}/{h6:<2}/{mrr:.2f}")
        print(f"{t:10}{n:>4}  " + "  ".join(f"{c:>28}" for c in cells))


def detail(index: dict, questions: list[dict], method: str, only_misses: bool) -> None:
    rows = run(index, questions, method)
    print(f"{'#':>3}  {'type':9} {'rank':>4}  question   ({method})")
    for q, rank, results in rows:
        if only_misses and rank is not None:
            continue
        top_title = results[0][1]["title"] if results else "(nothing)"
        print(f"{q['id']:>3}  {q['type']:9} {str(rank or 'miss'):>4}  {q['question']}"
              + ("" if rank == 1 else f"   [top: {top_title}]"))
    h3, h6, mrr = scores([r for _, r, _ in rows])
    print(f"\nHit@3 {h3}/{len(rows)}  Hit@6 {h6}/{len(rows)}  MRR {mrr:.2f}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    index = load_index()
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))

    known_titles = {c["title"] for c in index["chunks"]}
    for q in questions:
        for title in q["expected"]:
            if title not in known_titles:
                raise SystemExit(f"Question {q['id']}: expected page not in the index: {title!r}")

    if "--method" in args:
        detail(index, questions, args[args.index("--method") + 1], "--misses" in args)
    else:
        compare(index, questions)


if __name__ == "__main__":
    main()
