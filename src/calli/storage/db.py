"""SQLite storage layer for paper metadata.

Keeps all DB access in one place so ingestion, search, and anything else
that needs papers share the same connection/upsert logic rather than each
writing their own SQL.
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np

from calli.models.paper import Paper

SCHEMA_PATH = Path(__file__).parent / "schema.sql"
DEFAULT_DB_PATH = Path("data") / "calli.db"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a connection with sane defaults (FK enforcement, WAL mode)."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create tables/indexes if they don't already exist. Safe to call every run."""
    conn.executescript(SCHEMA_PATH.read_text())


def paper_exists(conn: sqlite3.Connection, arxiv_id: str) -> bool:
    row = conn.execute("SELECT 1 FROM papers WHERE arxiv_id = ?", (arxiv_id,)).fetchone()
    return row is not None


def upsert_paper(conn: sqlite3.Connection, paper: Paper) -> bool:
    """Insert a paper, or update it in place if it already exists.

    Returns True if this was a new paper, False if it already existed.
    """
    is_new = not paper_exists(conn, paper.arxiv_id)

    with conn:
        conn.execute(
            """
            INSERT INTO papers (
                arxiv_id, title, abstract, primary_category,
                published, updated, pdf_url, abs_url,
                comment, journal_ref, doi
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(arxiv_id) DO UPDATE SET
                title=excluded.title,
                abstract=excluded.abstract,
                primary_category=excluded.primary_category,
                published=excluded.published,
                updated=excluded.updated,
                pdf_url=excluded.pdf_url,
                abs_url=excluded.abs_url,
                comment=excluded.comment,
                journal_ref=excluded.journal_ref,
                doi=excluded.doi
            """,
            (
                paper.arxiv_id,
                paper.title,
                paper.abstract,
                paper.primary_category,
                paper.published.isoformat(),
                paper.updated.isoformat(),
                paper.pdf_url,
                paper.abs_url,
                paper.comment,
                paper.journal_ref,
                paper.doi,
            ),
        )

        for category_code in paper.categories:
            conn.execute("INSERT OR IGNORE INTO categories (code) VALUES (?)", (category_code,))
            conn.execute(
                "INSERT OR IGNORE INTO paper_categories (paper_id, category_code) VALUES (?, ?)",
                (paper.arxiv_id, category_code),
            )

        for order, author_name in enumerate(paper.authors):
            conn.execute("INSERT OR IGNORE INTO authors (name) VALUES (?)", (author_name,))
            author_id = conn.execute(
                "SELECT id FROM authors WHERE name = ?", (author_name,)
            ).fetchone()[0]
            conn.execute(
                """
                INSERT OR IGNORE INTO paper_authors (paper_id, author_id, author_order)
                VALUES (?, ?, ?)
                """,
                (paper.arxiv_id, author_id, order),
            )

    return is_new


def upsert_papers(conn: sqlite3.Connection, papers: Iterable[Paper]) -> tuple[int, int]:
    """Upsert many papers at once. Returns (new_count, updated_count)."""
    new_count = 0
    updated_count = 0
    for paper in papers:
        if upsert_paper(conn, paper):
            new_count += 1
        else:
            updated_count += 1
    return new_count, updated_count


# --- Embeddings -------------------------------------------------------
# Vectors are stored as raw float32 bytes rather than JSON/text: it's
# smaller, avoids floating-point round-tripping issues, and numpy can
# read it straight back with no parsing step.


def upsert_embedding(conn: sqlite3.Connection, paper_id: str, model: str, vector: np.ndarray) -> None:
    vector = np.asarray(vector, dtype=np.float32)
    with conn:
        conn.execute(
            """
            INSERT INTO paper_embeddings (paper_id, model, embedding, dim)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(paper_id, model) DO UPDATE SET
                embedding=excluded.embedding,
                dim=excluded.dim,
                created_at=datetime('now')
            """,
            (paper_id, model, vector.tobytes(), vector.shape[0]),
        )


def get_embedding(conn: sqlite3.Connection, paper_id: str, model: str) -> np.ndarray | None:
    row = conn.execute(
        "SELECT embedding, dim FROM paper_embeddings WHERE paper_id = ? AND model = ?",
        (paper_id, model),
    ).fetchone()
    if row is None:
        return None
    blob, dim = row
    return np.frombuffer(blob, dtype=np.float32, count=dim)


def get_all_embeddings(conn: sqlite3.Connection, model: str) -> list[tuple[str, np.ndarray]]:
    """Return (paper_id, vector) for every paper embedded with `model`."""
    rows = conn.execute(
        "SELECT paper_id, embedding, dim FROM paper_embeddings WHERE model = ?",
        (model,),
    ).fetchall()
    return [(pid, np.frombuffer(blob, dtype=np.float32, count=dim)) for pid, blob, dim in rows]


def papers_missing_embedding(conn: sqlite3.Connection, model: str) -> list[tuple[str, str, str]]:
    """(arxiv_id, title, abstract) for papers that don't yet have an embedding for `model`."""
    return conn.execute(
        """
        SELECT p.arxiv_id, p.title, p.abstract
        FROM papers p
        LEFT JOIN paper_embeddings pe
            ON pe.paper_id = p.arxiv_id AND pe.model = ?
        WHERE pe.paper_id IS NULL
        """,
        (model,),
    ).fetchall()


def get_papers_by_ids(conn: sqlite3.Connection, arxiv_ids: list[str]) -> dict[str, dict]:
    """Fetch full metadata for a set of papers, keyed by arxiv_id.

    Used to turn search_similar's (paper_id, score) pairs into something
    actually readable - title, abstract, links - rather than bare IDs.
    """
    if not arxiv_ids:
        return {}
    placeholders = ",".join("?" for _ in arxiv_ids)
    rows = conn.execute(
        f"""
        SELECT arxiv_id, title, abstract, primary_category, pdf_url, abs_url
        FROM papers
        WHERE arxiv_id IN ({placeholders})
        """,
        arxiv_ids,
    ).fetchall()
    return {
        row[0]: {
            "arxiv_id": row[0],
            "title": row[1],
            "abstract": row[2],
            "primary_category": row[3],
            "pdf_url": row[4],
            "abs_url": row[5],
        }
        for row in rows
    }


# --- Anisotropy correction: fit (rare, expensive) vs apply (constant, cheap) ---
#
# Raw transformer embeddings like SPECTER2's share a large, content-unrelated
# "background" that dominates cosine similarity and buries the actual
# topical signal (a documented property of this embedding family). Fixing
# it takes two corrections: subtracting the corpus mean, and removing the
# top variance directions (found via SVD over the whole corpus). FITTING
# those is expensive - dominated by the SVD, which scales with corpus size.
# APPLYING an already-fit correction to any vector is cheap - just a
# subtraction and a few dot products. Splitting these apart (fit once per
# corpus version, apply on every comparison) is what makes checking a small
# project cache meaningfully cheaper than a full corpus search; without the
# split, even a tiny cache check would cost as much as a full scan.


def fit_correction(conn: sqlite3.Connection, model: str, n_components: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Compute the mean vector and top variance components from the whole
    corpus, and persist them. Expensive - only call when the corpus has
    actually changed (new embeddings added), not per-query.
    """
    pairs = get_all_embeddings(conn, model)
    if not pairs:
        raise ValueError(f"No embeddings found for model {model!r}; nothing to fit a correction on.")

    matrix = np.stack([vector for _, vector in pairs])
    corpus_size, dim = matrix.shape

    mean_vector = matrix.mean(axis=0)
    centered = matrix - mean_vector

    # Don't remove more components than the corpus can meaningfully support:
    # removing even a handful from a small corpus can consume most of its
    # usable rank and strip real signal along with the noise.
    max_components = min(n_components, max(corpus_size // 10, 0), dim)
    if max_components > 0:
        _, _, directions = np.linalg.svd(centered, full_matrices=False)
        components = directions[:max_components]
    else:
        components = np.zeros((0, dim), dtype=np.float32)

    mean_vector = mean_vector.astype(np.float32)
    components = components.astype(np.float32)

    with conn:
        conn.execute(
            """
            INSERT INTO corpus_correction (model, n_components, mean_vector, components, dim, corpus_size)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(model, n_components) DO UPDATE SET
                mean_vector=excluded.mean_vector,
                components=excluded.components,
                dim=excluded.dim,
                corpus_size=excluded.corpus_size,
                computed_at=datetime('now')
            """,
            (model, n_components, mean_vector.tobytes(), components.tobytes(), dim, corpus_size),
        )

    return mean_vector, components


def get_correction(conn: sqlite3.Connection, model: str, n_components: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return the (mean_vector, components) correction for `model`, fitting
    it fresh only if it's missing or stale (the number of embedded papers
    has changed since it was last fit). Cheap when the stored correction is
    still current - one small SQLite read, no SVD.
    """
    row = conn.execute(
        "SELECT mean_vector, components, dim, corpus_size FROM corpus_correction WHERE model = ? AND n_components = ?",
        (model, n_components),
    ).fetchone()

    current_size = conn.execute(
        "SELECT COUNT(*) FROM paper_embeddings WHERE model = ?", (model,)
    ).fetchone()[0]

    if row is not None:
        mean_blob, components_blob, dim, stored_size = row
        if stored_size == current_size:
            mean_vector = np.frombuffer(mean_blob, dtype=np.float32, count=dim)
            n_component_rows = len(components_blob) // 4 // dim if dim else 0
            components = np.frombuffer(components_blob, dtype=np.float32).reshape(n_component_rows, dim)
            return mean_vector, components

    # Missing or stale - refit.
    return fit_correction(conn, model, n_components)


def apply_correction(vectors: np.ndarray, mean_vector: np.ndarray, components: np.ndarray) -> np.ndarray:
    """Apply an already-fit correction to one vector or a matrix of vectors.

    Cheap: a subtraction plus one projection-removal per component. Used
    identically whether correcting the query, a small cache, or the whole
    corpus - same correction, same function, every time, so a similarity
    threshold means the same thing on every path.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    is_single = vectors.ndim == 1
    if is_single:
        vectors = vectors[np.newaxis, :]

    corrected = vectors - mean_vector
    for component in components:
        corrected = corrected - np.outer(corrected @ component, component)

    return corrected[0] if is_single else corrected


def _cosine_similarities(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Cosine similarity of `query` against every row of `matrix`. Assumes
    both are already correction-applied; just normalizes and dot-products.
    """
    query_norm = query / (np.linalg.norm(query) + 1e-8)
    matrix_norms = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
    return matrix_norms @ query_norm


def search_similar(
    conn: sqlite3.Connection,
    model: str,
    query_vector: np.ndarray,
    top_k: int = 5,
    n_components_to_remove: int = 3,
) -> list[tuple[str, float]]:
    """Cosine similarity search over stored embeddings, as one matrix operation.

    Loads every vector for `model` into memory and scores all of them at
    once via numpy. If the corpus grows into the hundreds of thousands and
    this becomes measurably slow, that's the point to look at sqlite-vec
    (an in-process ANN-search SQLite extension) before anything heavier.

    Uses get_correction/apply_correction (see above) rather than fitting
    inline, so repeated calls reuse the same fit until the corpus changes.
    """
    pairs = get_all_embeddings(conn, model)
    if not pairs:
        return []

    paper_ids = [paper_id for paper_id, _ in pairs]
    matrix = np.stack([vector for _, vector in pairs])

    mean_vector, components = get_correction(conn, model, n_components_to_remove)

    matrix_corrected = apply_correction(matrix, mean_vector, components)
    query_corrected = apply_correction(np.asarray(query_vector, dtype=np.float32), mean_vector, components)

    similarities = _cosine_similarities(matrix_corrected, query_corrected)

    top_indices = np.argsort(-similarities)[:top_k]
    return [(paper_ids[i], float(similarities[i])) for i in top_indices]


_STOPWORDS = {
    "a", "an", "the", "is", "are", "do", "does", "how", "what", "why", "of",
    "in", "on", "for", "to", "and", "or", "with", "this", "that", "these",
    "those", "work", "works", "about", "can", "you",
}


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 2}


def search_hybrid(
    conn: sqlite3.Connection,
    model: str,
    query_vector: np.ndarray,
    query_text: str,
    top_k: int = 5,
    n_components_to_remove: int = 3,
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Combine embedding similarity with literal keyword overlap.

    Dense embeddings are good at conceptual similarity but can be fooled by
    incidental structural resemblance - e.g. a paper with zero topical
    connection to the query outranking one that literally has the query's
    key terms in its title. This blends an embedding-based ranking with a
    simple lexical-overlap ranking using Reciprocal Rank Fusion (RRF):
    each paper gets a rank from both methods, and the two ranks are
    combined rather than the raw scores. RRF is used specifically because
    it sidesteps having to normalize two very different, incomparable
    score scales (cosine similarity vs. a keyword-overlap count) - only
    the relative ORDER from each method matters, not the magnitude.
    """
    pairs = get_all_embeddings(conn, model)
    if not pairs:
        return []

    all_ids = [pid for pid, _ in pairs]

    # Full embedding ranking (same corrected similarity as search_similar,
    # just requesting every paper instead of only the top_k).
    embedding_ranked = search_similar(
        conn, model, query_vector, top_k=len(all_ids), n_components_to_remove=n_components_to_remove
    )
    embedding_rank = {paper_id: rank for rank, (paper_id, _) in enumerate(embedding_ranked)}

    # Full lexical ranking: how many distinct meaningful query terms appear
    # in each paper's title + abstract.
    query_terms = _tokenize(query_text)
    metadata = get_papers_by_ids(conn, all_ids)
    overlaps = {}
    for paper_id in all_ids:
        paper = metadata.get(paper_id)
        text = f"{paper['title']} {paper['abstract']}" if paper else ""
        overlaps[paper_id] = len(query_terms & _tokenize(text))

    # Competition ranking: papers with equal overlap SHARE a rank, instead of
    # being ordered by whatever order they happen to sit in the database
    # (which would silently favor the oldest-ingested papers on every tie).
    sorted_overlaps = sorted(overlaps.values(), reverse=True)
    first_index: dict[int, int] = {}
    for index, value in enumerate(sorted_overlaps):
        first_index.setdefault(value, index)
    lexical_rank = {paper_id: first_index[overlap] for paper_id, overlap in overlaps.items()}

    combined = []
    for paper_id in all_ids:
        rrf_score = 1.0 / (rrf_k + embedding_rank.get(paper_id, len(all_ids)))
        # A paper sharing NO meaningful words with the query gets no lexical
        # credit at all - "tied for last" isn't evidence of relevance.
        if overlaps[paper_id] > 0:
            rrf_score += 1.0 / (rrf_k + lexical_rank[paper_id])
        combined.append((paper_id, rrf_score))

    combined.sort(key=lambda item: -item[1])
    return combined[:top_k]


# --- Projects: a drifting topic centroid + a small "hot" paper cache ---
#
# The cache check and the full corpus search must use the EXACT SAME
# correction (get_correction above) so a relevance threshold means the same
# thing in both paths. The centroid itself is stored and updated in RAW
# (uncorrected) embedding space - correction is only ever applied at
# comparison time, same as any other vector.


def create_project(conn: sqlite3.Connection, name: str) -> int:
    cursor = conn.execute("INSERT INTO projects (name) VALUES (?)", (name,))
    conn.commit()
    return cursor.lastrowid


def get_project_by_name(conn: sqlite3.Connection, name: str) -> int | None:
    row = conn.execute("SELECT id FROM projects WHERE name = ?", (name,)).fetchone()
    return row[0] if row else None


def get_or_create_project(conn: sqlite3.Connection, name: str) -> int:
    project_id = get_project_by_name(conn, name)
    return project_id if project_id is not None else create_project(conn, name)


def update_centroid(
    conn: sqlite3.Connection, project_id: int, model: str, query_vector: np.ndarray, alpha: float = 0.3
) -> np.ndarray:
    """Update a project's topic centroid with a new question's embedding.

    Exponential moving average: new = alpha * query + (1 - alpha) * old.
    `alpha` controls how fast the centroid follows new questions versus how
    much it remembers the project's history - higher reacts faster to topic
    shifts, lower is steadier against a single off-topic question. On a
    project's first question, the centroid is just that question's vector.
    """
    query_vector = np.asarray(query_vector, dtype=np.float32)
    row = conn.execute("SELECT centroid FROM projects WHERE id = ?", (project_id,)).fetchone()
    existing_blob = row[0] if row is not None else None

    if existing_blob is None:
        new_centroid = query_vector
    else:
        old_centroid = np.frombuffer(existing_blob, dtype=np.float32, count=len(query_vector))
        new_centroid = (alpha * query_vector + (1 - alpha) * old_centroid).astype(np.float32)

    conn.execute(
        "UPDATE projects SET centroid = ?, centroid_model = ?, updated_at = datetime('now') WHERE id = ?",
        (new_centroid.tobytes(), model, project_id),
    )
    conn.commit()
    return new_centroid


def get_cached_paper_ids(conn: sqlite3.Connection, project_id: int) -> list[str]:
    rows = conn.execute(
        "SELECT paper_id FROM project_paper_cache WHERE project_id = ?", (project_id,)
    ).fetchall()
    return [r[0] for r in rows]


def upsert_cache_entries(conn: sqlite3.Connection, project_id: int, scored_paper_ids: list[tuple[str, float]]) -> None:
    """Insert or refresh cache rows. Reused papers get their relevance_score
    and last_surfaced_at updated and times_surfaced bumped; new ones are
    inserted fresh.
    """
    with conn:
        for paper_id, score in scored_paper_ids:
            conn.execute(
                """
                INSERT INTO project_paper_cache (project_id, paper_id, relevance_score)
                VALUES (?, ?, ?)
                ON CONFLICT(project_id, paper_id) DO UPDATE SET
                    relevance_score=excluded.relevance_score,
                    last_surfaced_at=datetime('now'),
                    times_surfaced=times_surfaced + 1
                """,
                (project_id, paper_id, score),
            )


def evict_from_cache(conn: sqlite3.Connection, project_id: int, paper_ids: list[str]) -> None:
    if not paper_ids:
        return
    placeholders = ",".join("?" for _ in paper_ids)
    with conn:
        conn.execute(
            f"DELETE FROM project_paper_cache WHERE project_id = ? AND paper_id IN ({placeholders})",
            (project_id, *paper_ids),
        )


def replace_cache(conn: sqlite3.Connection, project_id: int, scored_paper_ids: list[tuple[str, float]]) -> None:
    """Wholesale replace a project's cache (used after a full fallback
    search) so stale leftovers from before a topic shift don't linger.
    """
    with conn:
        conn.execute("DELETE FROM project_paper_cache WHERE project_id = ?", (project_id,))
    upsert_cache_entries(conn, project_id, scored_paper_ids)


def check_cache_sufficiency(
    conn: sqlite3.Connection,
    project_id: int,
    model: str,
    centroid: np.ndarray,
    top_k: int,
    threshold: float,
    n_components_to_remove: int = 3,
    query_vector: np.ndarray | None = None,
) -> tuple[list[tuple[str, float]], list[str]]:
    """Score cached papers individually, against the centroid and the query.

    Two different questions are being asked of each cached paper:
      - Is it still close to the project's overall topic (the centroid)? If
        not, it's evicted from the cache for good.
      - Is it relevant to THIS question (`query_vector`, if given)? If not,
        it can't be served right now. The centroid lags behind the user's
        questions (it's a moving average), so during a topic switch it keeps
        vouching for papers that have nothing to do with what was just asked;
        checking the query itself catches that.

    Returns (surviving, evicted): `surviving` are cached papers that pass
    both checks, as (paper_id, score) sorted best-first (score is the
    similarity to the query when one is given, else to the centroid);
    `evicted` are papers that failed the centroid check. A paper that passes
    the centroid but fails the query check is in neither list - it stays
    cached but isn't served. This only scores and splits; the caller decides
    what to do. Whether the cache is "sufficient" is a count
    (len(surviving) >= top_k), not an average, because an average can hide a
    cache that's half good and half garbage.
    """
    cached_ids = get_cached_paper_ids(conn, project_id)
    if not cached_ids:
        return [], []

    mean_vector, components = get_correction(conn, model, n_components_to_remove)
    centroid_corrected = apply_correction(centroid, mean_vector, components)

    vectors = [get_embedding(conn, paper_id, model) for paper_id in cached_ids]
    valid = [(pid, vec) for pid, vec in zip(cached_ids, vectors) if vec is not None]
    missing = [pid for pid, vec in zip(cached_ids, vectors) if vec is None]
    if not valid:
        return [], cached_ids

    matrix = np.stack([vec for _, vec in valid])
    matrix_corrected = apply_correction(matrix, mean_vector, components)
    centroid_sims = _cosine_similarities(matrix_corrected, centroid_corrected)

    if query_vector is not None:
        query_corrected = apply_correction(np.asarray(query_vector, dtype=np.float32), mean_vector, components)
        query_sims = _cosine_similarities(matrix_corrected, query_corrected)
    else:
        query_sims = centroid_sims

    surviving = []
    evicted = list(missing)
    for (paper_id, _), centroid_score, query_score in zip(valid, centroid_sims, query_sims):
        if centroid_score < threshold:
            evicted.append(paper_id)
        elif query_score >= threshold:
            surviving.append((paper_id, float(query_score)))

    surviving.sort(key=lambda item: -item[1])
    return surviving, evicted


def add_turn(
    conn: sqlite3.Connection, project_id: int, question: str, answer: str, cited_paper_ids: list[str]
) -> None:
    conn.execute(
        "INSERT INTO project_turns (project_id, question, answer, cited_paper_ids) VALUES (?, ?, ?, ?)",
        (project_id, question, answer, json.dumps(cited_paper_ids)),
    )
    conn.commit()


def get_project_turns(conn: sqlite3.Connection, project_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT question, answer, cited_paper_ids, created_at FROM project_turns WHERE project_id = ? ORDER BY id",
        (project_id,),
    ).fetchall()
    return [
        {
            "question": q,
            "answer": a,
            "cited_paper_ids": json.loads(cited) if cited else [],
            "created_at": created_at,
        }
        for q, a, cited, created_at in rows
    ]