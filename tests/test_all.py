"""Consolidated tests: schema, correction caching, retrieval quality, hybrid
tie-handling, project cache mechanism, and project-aware ask().

Uses synthetic embeddings with the SAME statistical shape as real SPECTER2
output: large per-paper variance along a few shared directions (anisotropy)
plus a much smaller topic signal, across a DIVERSE set of topics. (Test data
that doesn't look like that - e.g. a single fixed background offset, or only
two concentrated topic clusters - makes component removal strip real signal,
which is a flaw in the test data, not in the code.)
"""
import os, sys, time, types
for name, attrs in {"torch": {"no_grad": lambda: (yield)}, "adapters": {"AutoAdapterModel": object}, "transformers": {"AutoTokenizer": object}}.items():
    m = types.ModuleType(name); [setattr(m, k, v) for k, v in attrs.items()]; sys.modules[name] = m
sys.path.insert(0, "src")

import numpy as np
from calli.storage.db import *
from calli.retrieval.ask import ask

MODEL = "specter2"
dim = 768


def fresh_db(path):
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(path + suffix):
            os.remove(path + suffix)
    conn = get_connection(path)
    init_db(conn)
    return conn


def add_paper(conn, pid, title, vec, abstract=None):
    conn.execute(
        "INSERT OR IGNORE INTO papers (arxiv_id,title,abstract,primary_category,published,updated,pdf_url,abs_url) "
        "VALUES (?,?,?,'cs.LG','2020-01-01','2020-01-01','x','y')",
        (pid, title, abstract or title),
    )
    upsert_embedding(conn, pid, MODEL, vec)


def make_world(seed):
    rng = np.random.default_rng(seed)
    dirs = [rng.normal(size=dim) for _ in range(3)]
    dirs = [v / np.linalg.norm(v) for v in dirs]
    topic_a = rng.normal(size=dim) * 0.8
    others = [rng.normal(size=dim) * 0.8 for _ in range(15)]

    def make_vec(topic):
        w = rng.normal(size=3) * 6
        return (sum(wi * di for wi, di in zip(w, dirs)) + topic + rng.normal(size=dim) * 0.1).astype(np.float32)

    return rng, topic_a, others, make_vec


# ---- 1. Schema ------------------------------------------------------------
conn = fresh_db("t_schema.db")
tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
expected = {"papers", "authors", "paper_authors", "categories", "paper_categories", "paper_embeddings",
            "corpus_correction", "projects", "project_paper_cache", "project_turns"}
assert expected <= tables, f"missing tables: {expected - tables}"
init_db(conn)  # idempotent: second call must be a harmless no-op
conn.close()
print("1. schema OK (all tables present, init_db idempotent)")

# ---- 2. Correction: fit once, reuse, refit when corpus changes -------------
conn = fresh_db("t_corr.db")
rng, topic_a, others, make_vec = make_world(1)
for i in range(60):
    add_paper(conn, f"p{i}", f"paper {i}", make_vec(others[i % 15]))
conn.commit()
t = time.perf_counter(); m1, c1 = get_correction(conn, MODEL); first = time.perf_counter() - t
t = time.perf_counter(); m2, c2 = get_correction(conn, MODEL); second = time.perf_counter() - t
assert np.allclose(m1, m2) and np.allclose(c1, c2) and second < first / 3
add_paper(conn, "new", "new paper", make_vec(others[0])); conn.commit()
m3, _ = get_correction(conn, MODEL)
assert not np.allclose(m1, m3), "adding an embedding must trigger a refit"
conn.close()
print(f"2. correction caching OK (fit {first*1000:.1f}ms -> cached {second*1000:.2f}ms, refit on corpus change)")

# ---- 3. Retrieval quality at realistic scale -------------------------------
conn = fresh_db("t_quality.db")
rng, topic_a, others, make_vec = make_world(3)
for i in range(232):
    add_paper(conn, f"o{i}", f"other {i}", make_vec(others[i % 15]))
for i in range(3):
    add_paper(conn, f"d{i}", f"diffusion {i}", make_vec(topic_a))
conn.commit()
res = search_similar(conn, MODEL, make_vec(topic_a), top_k=8)
assert {p for p, _ in res[:3]} == {"d0", "d1", "d2"}
gap = min(s for p, s in res if p.startswith("d")) - max(s for p, s in res if not p.startswith("d"))
assert gap > 0.3, gap
conn.close()
print(f"3. retrieval quality OK (235 papers, all 3 targets on top, gap {gap:.2f})")

# ---- 4. Hybrid: keyword overlap helps; zero overlap must NOT inject noise --
conn = fresh_db("t_hybrid.db")
rng, topic_a, others, make_vec = make_world(5)
base = rng.normal(size=dim)
papers = [
    ("real_match", "A Tutorial on Diffusion Theory", "An introduction to diffusion models.", 0.90),
    ("noise_paper", "MAVIS: Managing Datacenters using Smartphones", "A system for datacenter management.", 0.95),
    ("weak_match", "Energy-Based Models and Diffusion", "Joint training of diffusion models.", 0.70),
]
for pid, title, abstract, scale in papers:
    add_paper(conn, pid, title, (base * scale + rng.normal(size=dim) * 0.1).astype(np.float32), abstract)
conn.commit()
qv = (base * 0.92).astype(np.float32)
pure = [p for p, _ in search_similar(conn, MODEL, qv, top_k=3)]
assert pure.index("noise_paper") < pure.index("real_match"), "setup should reproduce the embedding-only failure"
hybrid = [p for p, _ in search_hybrid(conn, MODEL, qv, "how do diffusion models work?", top_k=3)]
assert hybrid.index("real_match") < hybrid.index("noise_paper"), "keyword overlap should fix the order"
# Zero overlap anywhere => the lexical signal must contribute nothing, so
# hybrid order must equal pure embedding order (before the fix, ties were
# broken by insertion order, boosting the oldest-ingested papers).
no_overlap = [p for p, _ in search_hybrid(conn, MODEL, qv, "zzzqx wwwyk", top_k=3)]
assert no_overlap == pure, (no_overlap, pure)
conn.close()
print("4. hybrid OK (keywords fix ordering; zero-overlap query adds no insertion-order bias)")

# ---- 5. Project cache mechanism + project-aware ask() ----------------------
conn = fresh_db("t_ask.db")
rng, topic_a, others, make_vec = make_world(10)
for i in range(30):
    add_paper(conn, f"a{i}", f"diffusion paper {i}", make_vec(topic_a))
for i in range(60):
    add_paper(conn, f"b{i}", f"other paper {i}", make_vec(others[i % 15]))
conn.commit()


class FakeEmbedder:
    def __init__(self): self.vecs = {}
    def embed_query(self, text): return self.vecs[text]


fake = FakeEmbedder()
pid = get_or_create_project(conn, "p")
assert get_or_create_project(conn, "p") == pid, "get_or_create_project must be idempotent"

sources, topic_hits = [], []
plan = [("qa1", topic_a)] + [(f"qa{i}", topic_a) for i in (2, 3, 4)] + [(f"qd{i}", others[0]) for i in range(4)]
for text, topic in plan:
    fake.vecs[text] = make_vec(topic)
    results = ask(conn, fake, text, top_k=5, project_id=pid, cache_threshold=0.3)
    sources.append(results[0]["source"])
    wanted = "a" if topic is topic_a else "b"
    topic_hits.append(sum(r["arxiv_id"].startswith(wanted) for r in results))

print("   sources:   ", sources)
print("   on-topic:  ", topic_hits)
assert sources[0] == "search", "first question has an empty cache, so it must run a full search"
assert "cache" in sources[1:4], "repeat questions on the same topic should be served from the cache at least sometimes"
assert topic_hits[0] == 5, "first search should return only topic-A papers"
# Topic switch: must NOT be served stale topic-A papers from the cache.
assert sources[4] == "search", "first off-topic question must trigger a full search, not reuse stale cache"
assert topic_hits[4] >= 4, "off-topic search should find the (4) papers that actually match the new topic"

cached_before = set(get_cached_paper_ids(conn, pid))
assert len(cached_before) == 5

add_turn(conn, pid, "q", "a", ["a0", "a1"])
turns = get_project_turns(conn, pid)
assert len(turns) == 1 and turns[0]["cited_paper_ids"] == ["a0", "a1"]

# Project-less ask() still works and never touches the cache.
r = ask(conn, fake, "qa1", top_k=5)
assert r[0]["source"] == "search" and set(get_cached_paper_ids(conn, pid)) == cached_before
conn.close()
print("5. project cache + ask() OK (reuses on same topic, refuses stale cache on topic switch, history stored)")

for f in os.listdir("."):
    if f.startswith("t_") and ".db" in f:
        os.remove(f)
print("\nALL TESTS PASSED")