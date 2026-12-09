"""Ties together embedding a question and ranking stored papers against it.

Without a project, every question runs a full hybrid search over the corpus.
With a project, the project's cached "hot" papers get checked first, and the
full corpus search only runs when the cache can't cover the question.
"""
from __future__ import annotations

import sqlite3

from calli.embeddings.specter2 import MODEL_NAME, Specter2Embedder
from calli.storage.db import (
    check_cache_sufficiency,
    evict_from_cache,
    get_papers_by_ids,
    replace_cache,
    search_hybrid,
    update_centroid,
    upsert_cache_entries,
)


def ask(
    conn: sqlite3.Connection,
    embedder: Specter2Embedder,
    question: str,
    top_k: int = 5,
    model: str = MODEL_NAME,
    project_id: int | None = None,
    cache_threshold: float = 0.3,
    centroid_alpha: float = 0.3,
) -> list[dict]:
    """Given a natural-language question, return the top_k most relevant papers.

    Each result is the paper's metadata plus:
      - "score": ranking score. NOTE its scale depends on "source": from a
        full search it's a Reciprocal Rank Fusion score (small numbers, only
        meaningful for ordering); from the cache it's a corrected cosine
        similarity to the question. Don't compare across.
      - "source": "search" (full hybrid search ran) or "cache" (served from
        the project's cached papers, skipping the full corpus scan).

    With a project_id:
      1. Update the project's centroid with this question (always in raw
         embedding space; correction is only applied at comparison time).
      2. Score each cached paper individually. Papers too far from the
         corrected centroid are evicted; papers not relevant to THIS question
         aren't served (the centroid lags behind topic switches, so checking
         the question itself is what stops it serving stale papers).
      3. If at least top_k cached papers qualify, serve them directly.
         Otherwise run a full hybrid search and replace the cache with its
         results. (Partial refills aren't worth it: with brute-force search a
         search for 3 papers costs the same as a search for 10.)

    `cache_threshold` is an empirical knob, not a universal constant - the
    right value depends on your corpus and has to be calibrated against it.
    """
    query_vector = embedder.embed_query(question)

    ranked: list[tuple[str, float]] | None = None
    source = "search"

    if project_id is not None:
        centroid = update_centroid(conn, project_id, model, query_vector, alpha=centroid_alpha)
        surviving, evicted = check_cache_sufficiency(
            conn, project_id, model, centroid, top_k=top_k, threshold=cache_threshold,
            query_vector=query_vector,
        )
        evict_from_cache(conn, project_id, evicted)

        if len(surviving) >= top_k:
            ranked = surviving[:top_k]
            source = "cache"
            upsert_cache_entries(conn, project_id, ranked)

    if ranked is None:
        ranked = search_hybrid(conn, model, query_vector, question, top_k=top_k)
        if project_id is not None:
            replace_cache(conn, project_id, ranked)

    metadata_by_id = get_papers_by_ids(conn, [paper_id for paper_id, _ in ranked])

    results = []
    for paper_id, score in ranked:
        paper = metadata_by_id.get(paper_id)
        if paper is None:
            continue  # embedding exists but metadata is missing somehow; skip rather than crash
        results.append({**paper, "score": score, "source": source})
    return results