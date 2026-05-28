from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from helpdesk_rag.config import PROJECT_ROOT, load_settings
from helpdesk_rag.indexer import build_index
from helpdesk_rag.rag import RagPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="IT support RAG assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index documents into ChromaDB")
    index_parser.add_argument("--reset", action="store_true", help="Delete and rebuild the collection")

    ask_parser = subparsers.add_parser("ask", help="Ask a question from the CLI")
    ask_parser.add_argument("question", help="Question to answer")

    subparsers.add_parser("evaluate", help="Run simple routing/source evaluation")

    args = parser.parse_args()
    settings = load_settings()

    try:
        if args.command == "index":
            stats = build_index(settings, reset=args.reset)
            print(f"Indexed {stats.documents} documents into {stats.chunks} chunks.")
            print(f"Collection: {stats.collection}")
        elif args.command == "ask":
            rag = RagPipeline(settings)
            result = rag.answer(args.question)
            print(f"Route: {result.route.route or 'all'} ({result.route.reason})")
            print()
            print(result.answer)
        elif args.command == "evaluate":
            _evaluate(settings)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def _evaluate(settings) -> None:
    eval_path = PROJECT_ROOT / "eval" / "questions.csv"
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluation file does not exist: {eval_path}")

    rag = RagPipeline(settings)
    total = 0
    route_hits = 0
    source_hits = 0

    for row in _read_eval_rows(eval_path):
        total += 1
        result = rag.answer(row["question"])
        sources = result.sources
        route_ok = (result.route.route or "all") == row["expected_route"]
        source_ok = any(row["expected_source_contains"] in source for source in sources)
        route_hits += int(route_ok)
        source_hits += int(source_ok)
        print(f"Q: {row['question']}")
        print(f"  route={result.route.route or 'all'} expected={row['expected_route']} ok={route_ok}")
        print(f"  sources={sources} expected_contains={row['expected_source_contains']} ok={source_ok}")

    print()
    print(f"Route accuracy: {route_hits}/{total}")
    print(f"Source hit rate: {source_hits}/{total}")


def _read_eval_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as csvfile:
        return list(csv.DictReader(csvfile))


if __name__ == "__main__":
    main()
