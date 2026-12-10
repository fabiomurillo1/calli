"""Ask a question and get back a synthesized, cited answer plus the papers behind it.

Requires that ingest.py and embed.py have already been run - this only
searches papers that are already in the database with embeddings. Also
requires ANTHROPIC_API_KEY (in the environment or a .env file) for the
synthesis step.

Without --project, every question is independent. With --project NAME, the
question is part of a named research project: its topic centroid and cached
papers carry over between runs, and each question/answer is saved to the
project's conversation history.

Example:
    python scripts/ask.py "how do retrieval methods handle out-of-distribution queries?"
    python scripts/ask.py "How do diffusion models work?" --project diffusion-research
    python scripts/ask.py "transformer architectures for long documents" --top-k 3
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from calli.embeddings.specter2 import Specter2Embedder
from calli.retrieval.ask import ask
from calli.storage.db import add_turn, get_connection, get_or_create_project, init_db
from calli.synthesis.synthesize import synthesize_answer

load_dotenv()  # reads .env in the project root, if present; harmless if not

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "calli.db"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask Calli a research question")
    parser.add_argument("question", nargs="+", help="Your question, in natural language")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--db-path", default=None)
    parser.add_argument(
        "--project",
        default=None,
        help="Name of a research project (created if new). Enables the paper cache and saves history.",
    )
    parser.add_argument(
        "--cache-threshold",
        type=float,
        default=0.3,
        help="Min corrected similarity to the project centroid for a cached paper to survive",
    )
    parser.add_argument(
        "--no-synthesis",
        action="store_true",
        help="Skip the LLM synthesis step and just show ranked papers",
    )
    args = parser.parse_args()
    args.question = " ".join(args.question)

    db_path = Path(args.db_path) if args.db_path else DEFAULT_DB_PATH

    conn = get_connection(db_path)
    init_db(conn)

    project_id = get_or_create_project(conn, args.project) if args.project else None

    print("Loading SPECTER2...")
    embedder = Specter2Embedder()

    results = ask(
        conn,
        embedder,
        args.question,
        top_k=args.top_k,
        project_id=project_id,
        cache_threshold=args.cache_threshold,
    )

    if not results:
        print("No results - have you run ingest.py and embed.py yet?")
        conn.close()
        return

    source = results[0]["source"]
    header = f"Top {len(results)} papers for: \"{args.question}\""
    if project_id is not None:
        header += f"  [project: {args.project}, served from {'CACHE' if source == 'cache' else 'full search'}]"
    print(f"\n{header}\n")
    for i, paper in enumerate(results, start=1):
        print(f"{i}. [{paper['score']:.3f}] {paper['title']}")
        print(f"   {paper['arxiv_id']} - {paper['abs_url']}")
        print()

    if args.no_synthesis:
        conn.close()
        return

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("(Skipping synthesis: ANTHROPIC_API_KEY isn't set in the environment or .env.)")
        conn.close()
        return

    print("Synthesizing answer...\n")
    answer = synthesize_answer(args.question, results)
    print(answer)

    if project_id is not None:
        add_turn(conn, project_id, args.question, answer, [p["arxiv_id"] for p in results])

    conn.close()


if __name__ == "__main__":
    main()