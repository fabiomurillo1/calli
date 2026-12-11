"""Tests scripts/cache_test.py: output matches the real cache check, and it is truly read-only.
Run from project root: python tests/test_cache_test.py"""
import contextlib, importlib.util, io, os, re, sys, types
for name, attrs in {"torch": {"no_grad": lambda: (yield)}, "adapters": {"AutoAdapterModel": object}, "transformers": {"AutoTokenizer": object}}.items():
    m = types.ModuleType(name); [setattr(m, k, v) for k, v in attrs.items()]; sys.modules[name] = m
sys.path.insert(0, "src")
import numpy as np
from calli.storage.db import *

MODEL, dim = "specter2", 768
DB = "t_ct.db"
for s in ("", "-wal", "-shm"):
    if os.path.exists(DB + s): os.remove(DB + s)
conn = get_connection(DB); init_db(conn)

rng = np.random.default_rng(3)
dirs = [rng.normal(size=dim) for _ in range(3)]; dirs = [v / np.linalg.norm(v) for v in dirs]
topic_a = rng.normal(size=dim) * 0.8
others = [rng.normal(size=dim) * 0.8 for _ in range(15)]
def vec(topic):
    w = rng.normal(size=3) * 6
    return (sum(a * b for a, b in zip(w, dirs)) + topic + rng.normal(size=dim) * 0.1).astype(np.float32)

for i in range(30):
    conn.execute("INSERT INTO papers (arxiv_id,title,abstract,primary_category,published,updated,pdf_url,abs_url) VALUES (?,?,?,'cs.LG','2020','2020','x','y')", (f"a{i}", f"Diffusion paper {i}", "diffusion"))
    upsert_embedding(conn, f"a{i}", MODEL, vec(topic_a))
for i in range(60):
    conn.execute("INSERT INTO papers (arxiv_id,title,abstract,primary_category,published,updated,pdf_url,abs_url) VALUES (?,?,?,'cs.LG','2020','2020','x','y')", (f"b{i}", f"Other paper {i}", "unrelated"))
    upsert_embedding(conn, f"b{i}", MODEL, vec(others[i % 15]))
conn.commit()
fit_correction(conn, MODEL)

pid = create_project(conn, "proj")
q_old = vec(topic_a)
update_centroid(conn, pid, MODEL, q_old)
# cache: the 4 on-topic papers closest to the question's neighbourhood + 1 off-topic one
mean_v, comps = get_correction(conn, MODEL, 3)
a_ids = [f"a{i}" for i in range(30)]
a_m = apply_correction(np.stack([get_embedding(conn, p, MODEL) for p in a_ids]), mean_v, comps)
sims = a_m @ apply_correction(q_old, mean_v, comps) / (np.linalg.norm(a_m, axis=1) * np.linalg.norm(apply_correction(q_old, mean_v, comps)))
best4 = [a_ids[i] for i in np.argsort(-sims)[:4]]
replace_cache(conn, pid, [(p, .1) for p in best4] + [("b5", .1)])

def snapshot():
    c = get_connection(DB)
    out = (c.execute("SELECT centroid, updated_at FROM projects").fetchall(),
           c.execute("SELECT * FROM project_paper_cache ORDER BY paper_id").fetchall(),
           c.execute("SELECT COUNT(*) FROM project_turns").fetchone(),
           c.execute("SELECT COUNT(*) FROM corpus_correction").fetchone())
    c.close(); return out
conn.close()

q_new = (q_old + rng.normal(size=dim) * 0.05).astype(np.float32)  # a similar, on-topic follow-up question
class FakeEmbedder:
    def embed_query(self, text): return q_new

spec = importlib.util.spec_from_file_location("ct", "scripts/cache_test.py")
ct = importlib.util.module_from_spec(spec); spec.loader.exec_module(ct)
ct.Specter2Embedder = FakeEmbedder

def run(*args):
    sys.argv = ["cache_test.py", *args, "--db-path", DB]
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        ct.main()
    return buf.getvalue()

before = snapshot()
out = run("how", "do", "diffusion", "models", "work?", "--project", "proj", "--cache-threshold", "0.3")
assert snapshot() == before, "cache_test must not change the database"
print("1. read-only: centroid, cache, turns, correction all unchanged")

# 2. verdicts must equal the real check_cache_sufficiency fed the same simulated centroid
conn = get_connection(DB)
stored = np.frombuffer(conn.execute("SELECT centroid FROM projects").fetchone()[0], dtype=np.float32)
sim_centroid = (0.3 * q_new + 0.7 * stored).astype(np.float32)
surviving, evicted = check_cache_sufficiency(conn, pid, MODEL, sim_centroid, top_k=5, threshold=0.3, query_vector=q_new)
conn.close()
rows = {}
for line in out.splitlines():
    m = re.match(r"\s*(-?\d\.\d+)x? +(-?\d\.\d+)x? +(EVICT|SERVE|keep, not served)\s+(\S+)", line)
    if m: rows[m.group(4)] = (float(m.group(1)), float(m.group(2)), m.group(3))
assert set(rows) == set(best4) | {"b5"}, rows
assert {p for p, v in rows.items() if v[2] == "SERVE"} == {p for p, _ in surviving}
assert {p for p, v in rows.items() if v[2] == "EVICT"} == set(evicted)
for p, s in surviving:
    assert abs(rows[p][1] - s) < 1e-3, (p, rows[p], s)
assert rows["b5"][2] != "SERVE"
print("2. per-paper verdicts and s_q match check_cache_sufficiency:", {p: v[2] for p, v in rows.items()})

# 3. outcome line + sweep + corpus listing
assert "need 5" in out and "full search" in out  # only 4 on-topic papers cached
assert "Threshold sweep" in out and "Best 10 papers in the whole corpus" in out
assert out.count("Diffusion paper") >= 8, "corpus top list should be mostly on-topic"
print("3. outcome line, sweep and corpus comparison present")

# 4. top-k 4 -> cache hit
out4 = run("diffusion", "models", "--project", "proj", "--top-k", "4", "--cache-threshold", "0.3")
assert "CACHE hit" in out4
print("4. on-topic question, top_k=4 -> CACHE hit")

# 5. unknown project: no creation
out5 = run("x", "--project", "nope")
assert "No project named" in out5
c = get_connection(DB); assert c.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 1; c.close()
print("5. unknown project reported, not created")

# 6. empty cache
c = get_connection(DB); create_project(c, "empty"); c.close()
assert "cache is empty" in run("diffusion", "--project", "empty")
print("6. empty cache handled")
print("\nALL CACHE_TEST TESTS PASSED")