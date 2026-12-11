"""Read-only diagnostic: show how a project's cached papers WOULD score for a question.

For every paper in the project's cache this prints the two numbers the cache
check uses (see check_cache_sufficiency in storage/db.py):

  s_c  corrected cosine(paper, project centroid)   -> below threshold = EVICT
  s_q  corrected cosine(paper, this question)      -> below threshold = NOT SERVED

and the verdict, then whether the cache would serve the question or a full
search would run. A threshold sweep at the end shows how the outcome changes
at other thresholds, and the best papers in the WHOLE corpus (by s_q) are
listed for comparison, so you can see what "genuinely relevant" scores look
like on your data before picking --cache-threshold.

Nothing is changed: no centroid update, no eviction, no cache refill, no
saved turn, and no LLM call (unless you pass --rewrite). The question is
embedded locally and the centroid is only simulated.

Example:
    python scripts/cache_test.py How do diffusion models work? --project diffusion-research
    python scripts/cache_test.py what are its limitations? --project diffusion-research --rewrite
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from calli.embeddings.specter2 import MODEL_NAME, Specter2Embedder
from calli.storage.db import (
    _cosine_similarities,
    apply_correction,
    get_all_embeddings,
    get_cached_paper_ids,
    get_connection,
    get_correction,
    get_embedding,
    get_papers_by_ids,
    get_project_by_name,
)

load_dotenv(override=True)

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "calli.db"
SWEEP_THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]


def _short(title: str, width: int = 58) -> str:
    return title if len(title) <= width else title[: width - 1] + "…"


def _verdict(s_c: float, s_q: float, threshold: float) -> str:
    if s_c < threshold:
        return "EVICT"
    if s_q >= threshold:
        return "SERVE"
    return "keep, not served"


def main() -> None:
    parser = argparse.ArgumentParser(description="Show per-paper cache scores for a question (read-only)")
    parser.add_argument("question", nargs="+", help="The question to test")
    parser.add_argument("--project", required=True, help="Project whose cache and centroid to inspect")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--cache-threshold", type=float, default=0.3)
    parser.add_argument("--centroid-alpha", type=float, default=0.3, help="Must match ask()'s alpha to be faithful")
    parser.add_argument("--corpus-top", type=int, default=10, help="How many best corpus papers to list for comparison")
    parser.add_argument("--db-path", default=None)
    parser.add_argument(
        "--rewrite",
        action="store_true",
        help="Rewrite the question using the project's history first (one cheap Haiku call), like ask.py does",
    )
    args = parser.parse_args()
    question = " ".join(args.question)

    db_path = Path(args.db_path) if args.db_path else DEFAULT_DB_PATH
    conn = get_connection(db_path)

    project_id = get_project_by_name(conn, args.project)
    if project_id is None:
        print(f'No project named "{args.project}". (This script never creates one.)')
        conn.close()
        return

    if args.rewrite:
        from calli.synthesis.rewrite import recent_context, rewrite_question

        turns, titles = recent_context(conn, project_id)
        if turns and os.environ.get("ANTHROPIC_API_KEY"):
            rewritten = rewrite_question(question, turns, titles)
            if rewritten != question:
                print(f'Follow-up rewritten as: "{rewritten}"')
            question = rewritten
        else:
            print("(Skipping rewrite: no saved turns or no ANTHROPIC_API_KEY.)")

    print("Loading SPECTER2...")
    embedder = Specter2Embedder()
    q_raw = np.asarray(embedder.embed_query(question), dtype=np.float32)

    # Simulate update_centroid WITHOUT writing it.
    row = conn.execute("SELECT centroid FROM projects WHERE id = ?", (project_id,)).fetchone()
    stored = row[0] if row else None
    if stored is None:
        centroid_raw = q_raw
        centroid_note = "no stored centroid yet -> centroid would just be this question"
    else:
        old = np.frombuffer(stored, dtype=np.float32, count=len(q_raw))
        centroid_raw = (args.centroid_alpha * q_raw + (1 - args.centroid_alpha) * old).astype(np.float32)
        centroid_note = f"simulated update: {args.centroid_alpha}*question + {1 - args.centroid_alpha:.1f}*stored centroid"

    mean_vector, components = get_correction(conn, MODEL_NAME, 3)
    centroid_c = apply_correction(centroid_raw, mean_vector, components)
    q_c = apply_correction(q_raw, mean_vector, components)

    print(f'\nQuestion : "{question}"')
    print(f"Project  : {args.project}   ({centroid_note})")
    print(f"Threshold: {args.cache_threshold}   top_k: {args.top_k}\n")

    # ---- cached papers ----
    cached_ids = get_cached_paper_ids(conn, project_id)
    rows = []  # (paper_id, s_c, s_q)
    missing = []
    if cached_ids:
        vecs = {pid: get_embedding(conn, pid, MODEL_NAME) for pid in cached_ids}
        valid = [pid for pid in cached_ids if vecs[pid] is not None]
        missing = [pid for pid in cached_ids if vecs[pid] is None]
        if valid:
            matrix_c = apply_correction(np.stack([vecs[pid] for pid in valid]), mean_vector, components)
            s_c = _cosine_similarities(matrix_c, centroid_c)
            s_q = _cosine_similarities(matrix_c, q_c)
            rows = [(pid, float(a), float(b)) for pid, a, b in zip(valid, s_c, s_q)]
    meta = get_papers_by_ids(conn, [pid for pid, _, _ in rows])

    if not rows:
        print("The project's cache is empty (first question, or everything was evicted) -> full search would run.\n")
    else:
        t = args.cache_threshold
        print(f"{'s_c':>6} {'s_q':>6}  {'verdict':<17} paper")
        print("-" * 100)
        for pid, sc, sq in sorted(rows, key=lambda r: -r[2]):
            title = meta[pid]["title"] if pid in meta else "(metadata missing)"
            c_mark = " " if sc >= t else "x"
            q_mark = " " if sq >= t else "x"
            print(f"{sc:6.3f}{c_mark} {sq:6.3f}{q_mark} {_verdict(sc, sq, t):<17} {pid}  {_short(title)}")
        if missing:
            print(f"({len(missing)} cached paper(s) have no embedding -> would be evicted)")
        print("(x = below threshold)\n")

        served = sum(1 for _, sc, sq in rows if _verdict(sc, sq, t) == "SERVE")
        outcome = "CACHE hit (no corpus scan)" if served >= args.top_k else "full search (cache can't cover it)"
        print(f"Survivors: {served}/{len(rows)} cached, need {args.top_k}  ->  {outcome}\n")

        print("Threshold sweep (same scores, different cutoffs):")
        print(f"  {'thr':>5} {'evict':>6} {'serve':>6}   outcome")
        for thr in SWEEP_THRESHOLDS:
            ev = sum(1 for _, sc, _ in rows if sc < thr)
            sv = sum(1 for _, sc, sq in rows if sc >= thr and sq >= thr)
            result = "CACHE" if sv >= args.top_k else "full search"
            print(f"  {thr:5.2f} {ev:6d} {sv:6d}   {result}")
        print()

    # ---- best papers in the whole corpus, for scale ----
    pairs = get_all_embeddings(conn, MODEL_NAME)
    if pairs:
        ids = [pid for pid, _ in pairs]
        matrix_c = apply_correction(np.stack([vec for _, vec in pairs]), mean_vector, components)
        sq_all = _cosine_similarities(matrix_c, q_c)
        order = np.argsort(-sq_all)[: args.corpus_top]
        cached_set = set(cached_ids)
        meta_all = get_papers_by_ids(conn, [ids[i] for i in order])
        print(f"Best {len(order)} papers in the whole corpus by s_q (what a full search's embedding side would see):")
        print(f"  {'s_q':>6}  {'cached?':<8} paper")
        for i in order:
            pid = ids[i]
            title = meta_all[pid]["title"] if pid in meta_all else "(metadata missing)"
            print(f"  {sq_all[i]:6.3f}  {'yes' if pid in cached_set else '-':<8} {pid}  {_short(title)}")
        print(
            f"\nCorpus s_q: max {sq_all.max():.3f}, median {float(np.median(sq_all)):.3f}, "
            f"{int((sq_all >= args.cache_threshold).sum())}/{len(sq_all)} papers >= {args.cache_threshold}"
        )
        print("Tip: a good threshold sits below the s_q of papers you'd call relevant and above the bulk of the corpus.")

    conn.close()


if __name__ == "__main__":
    main()