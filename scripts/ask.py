"""Ask a question and get back a synthesized, cited answer plus the papers behind it.

Requires that ingest.py and embed.py have already been run - this only
searches papers that are already in the database with embeddings. Also
requires ANTHROPIC_API_KEY (in the environment or a .env file) for the
synthesis step.

Without --project, every question is independent. With --project NAME, the
question is part of a named research project: its topic centroid and cached
papers carry over between runs, each question/answer is saved to the
project's history, and follow-up questions ("what are its limitations?",
"tell me more about the second paper") are rewritten into standalone
questions using that history before searching.

Example:
    python scripts/ask.py How do diffusion models work? --project diffusion-research
    python scripts/ask.py "What are its limitations?" --project diffusion-research
    python scripts/ask.py transformer architectures for long documents --top-k 3

Quotes around the question are optional, except when it contains characters
PowerShell treats specially (apostrophes, commas, semicolons, parentheses).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from calli.embeddings.specter2 import Specter2Embedder
from calli.retrieval.ask import ask
from calli.storage.db import add_turn, get_connection, get_or_create_project, init_db
from calli.synthesis.rewrite import recent_context, rewrite_question
from calli.synthesis.synthesize import synthesize_answer

load_dotenv(override=True)  # reads .env in the project root, if present; harmless if not

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "calli.db"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask Calli a research question")
    parser.add_argument("question", nargs="+", help="Your question, in natural language")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--db-path", default=None)
    parser.add_argument(
        "--project",
        default=None,
        help="Name of a research project (created if new). Enables the paper cache, saved history, and follow-ups.",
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
        help="Skip all LLM calls (synthesis AND follow-up rewriting) and just show ranked papers",
    )
    parser.add_argument(
        "--no-rewrite",
        action="store_true",
        help="Don't rewrite follow-ups into standalone questions; search with your exact words",
    )
    args = parser.parse_args()
    args.question = " ".join(args.question)

    db_path = Path(args.db_path) if args.db_path else DEFAULT_DB_PATH

    conn = get_connection(db_path)
    init_db(conn)

    project_id = get_or_create_project(conn, args.project) if args.project else None
    can_call_llm = bool(os.environ.get("ANTHROPIC_API_KEY")) and not args.no_synthesis

    # Follow-up handling: needs a project (that's where history lives) and at
    # least one saved turn. The rewritten question is what gets searched and
    # fed to the centroid; the user's original wording is what gets saved.
    recent_turns, last_titles = recent_context(conn, project_id) if project_id is not None else ([], [])
    search_question = args.question
    if recent_turns and can_call_llm and not args.no_rewrite:
        search_question = rewrite_question(args.question, recent_turns, last_titles)
        if search_question != args.question:
            print(f'Follow-up rewritten as: "{search_question}"')

    print("Loading SPECTER2...")
    embedder = Specter2Embedder()

    results = ask(
        conn,
        embedder,
        search_question,
        top_k=args.top_k,
        project_id=project_id,
        cache_threshold=args.cache_threshold,
    )

    if not results:
        print("No results - have you run ingest.py and embed.py yet?")
        conn.close()
        return

    source = results[0]["source"]
    header = f"Top {len(results)} papers for: \"{search_question}\""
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
    answer = synthesize_answer(search_question, results, history=recent_turns)
    print(answer)

    if project_id is not None:
        add_turn(conn, project_id, args.question, answer, [p["arxiv_id"] for p in results])

    conn.close()


if __name__ == "__main__":
    main()