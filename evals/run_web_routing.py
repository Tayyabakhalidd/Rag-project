"""Assignment 07: routing accuracy and extra latency of the web search route.

Runs the 12 questions in data/web_golden_questions.json through the real QA
service with WEB_SEARCH_ENABLED=true. Each question makes one live Groq call
(plus one Gemini embedding call). Your uploaded documents must already be in the
app's data folder.

Run from the project folder, with the venv active and .env filled in:

    python -m evals.run_web_routing

Writes evals/results/web_routing_<timestamp>/routing.csv and summary.md.
Nothing is printed except counts and timings. Keys are never printed.
"""

import argparse
import asyncio
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from app.config import PROJECT_ROOT, Settings
from app.errors import UpstreamRateLimitedError
from app.main import create_app

QUESTIONS_PATH = PROJECT_ROOT / "data" / "web_golden_questions.json"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"


def route_is_right(item: dict, result) -> bool:
    """The answer came from the source the question needs. Neither: no answer is invented."""
    if item["type"] == "docs":
        return result.answer_source == "documents"
    if item["type"] == "web":
        return result.answer_source == "web"
    return result.answer_source is None  # neither: nothing may be presented as an answer


async def ask_with_retry(qa, question: str):
    """One retry after a short wait if the provider's rate limit is hit."""
    try:
        return await qa.ask(question)
    except UpstreamRateLimitedError:
        print("Rate limit reached. Waiting 90 seconds, then retrying once.")
        await asyncio.sleep(90)
        return await qa.ask(question)


async def run_all(qa, items: list[dict], pause: float) -> list[dict]:
    rows = []
    for index, item in enumerate(items):
        if index and pause:
            await asyncio.sleep(pause)  # spreads the token use over time (per-minute limits)
        try:
            result = await ask_with_retry(qa, item["question"])
        except Exception as exc:  # keep the rows already measured
            print(f"Stopped at {item['id']}: {type(exc).__name__}. Saving the {len(rows)} finished questions.")
            break
        rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "expected_search": item["expected_search"],
                "searched": result.searched,
                "routing_correct": result.searched == item["expected_search"],
                "answer_source": result.answer_source or "",
                "refusal_reason": result.refusal_reason or "",
                "answer_route_correct": route_is_right(item, result),
                "web_sources": len(result.web_sources),
                "latency_ms": result.latency_ms,
                "answer": " ".join(result.answer.split())[:300],  # for manual review in the write-up
            }
        )
        print(f"{item['id']} searched={result.searched} source={result.answer_source or '-'}")  # counts only
    return rows


def share(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "n/a"


def summarise(rows: list[dict]) -> str:
    total = len(rows)
    lines = [
        "# Web routing results (Assignment 07)",
        "",
        f"Questions finished: {total} of 12 (fewer means the run stopped early, see the terminal).",
        f"Questions in this summary: {total}. Routing accuracy (searched == expected_search): "
        f"{share(sum(r['routing_correct'] for r in rows), total)}.",
        f"Answer from the right source: {share(sum(r['answer_route_correct'] for r in rows), total)}.",
        "",
        "## By question type",
        "",
        "| Type | Questions | Routing right | Answer source right |",
        "|---|---|---|---|",
    ]
    for kind in ("docs", "web", "neither"):
        part = [r for r in rows if r["type"] == kind]
        lines.append(
            f"| {kind} | {len(part)} | {share(sum(r['routing_correct'] for r in part), len(part))} "
            f"| {share(sum(r['answer_route_correct'] for r in part), len(part))} |"
        )

    no_search = [r["latency_ms"] for r in rows if not r["searched"]]
    searched = [r["latency_ms"] for r in rows if r["searched"]]
    lines += ["", "## Latency (ms)", ""]
    if no_search and searched:
        lines.append(f"- Median without a search: {statistics.median(no_search):.0f} ms (n={len(no_search)})")
        lines.append(f"- Median with a search: {statistics.median(searched):.0f} ms (n={len(searched)})")
        lines.append(f"- Extra latency from a search (difference of medians): "
                     f"{statistics.median(searched) - statistics.median(no_search):.0f} ms")
    else:
        lines.append("- Not enough runs in one group to compare (need both searched and non-searched answers).")

    wrong = [r for r in rows if not r["routing_correct"] or not r["answer_route_correct"]]
    lines += ["", "## Questions to analyse in EVAL.md", ""]
    if not wrong:
        lines.append("None. Every routing decision and answer source matched the expectation.")
    for r in wrong:
        lines.append(f"- {r['id']} ({r['type']}): searched={r['searched']}, source={r['answer_source'] or 'none'}, "
                     f"refusal={r['refusal_reason'] or 'none'}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the web routing evaluation.")
    parser.add_argument("--model", default=None, help="Answer model for this run only (default: LLM_MODEL in .env)")
    parser.add_argument("--pause", type=float, default=45.0, help="Seconds to wait between questions (default 45)")
    parser.add_argument("--only", default=None, help="Run only these question IDs, comma-separated (e.g. w12)")
    args = parser.parse_args()
    settings = Settings(web_search_enabled=True, llm_model=args.model or None)
    if not (settings.groq_configured and settings.gemini_configured):
        raise SystemExit("Set GROQ_API_KEY, LLM_MODEL, GEMINI_API_KEY and EMBEDDING_MODEL in .env first.")
    app = create_app(settings)
    items = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    if args.only:
        wanted = {part.strip() for part in args.only.split(",")}
        items = [item for item in items if item["id"] in wanted]
    rows = asyncio.run(run_all(app.state.qa_service, items, args.pause))
    if not rows:
        raise SystemExit("No question finished. Nothing was saved.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS_DIR / f"web_routing_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "routing.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.md").write_text(summarise(rows), encoding="utf-8")
    print(f"Done. Results in {out}")


if __name__ == "__main__":
    main()
