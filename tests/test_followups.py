"""Tests for follow-up rewriting + history-aware synthesis.

Run from the project root:  python tests/test_followups.py

Claude calls are faked (no key/network needed) and SPECTER2 is replaced by a
lookup table of synthetic vectors, but the database, ask(), the cache logic,
and scripts/ask.py's main() are the real code.
"""
import importlib.util, os, sys, types
for name, attrs in {"torch": {"no_grad": lambda: (yield)}, "adapters": {"AutoAdapterModel": object}, "transformers": {"AutoTokenizer": object}}.items():
    m = types.ModuleType(name); [setattr(m, k, v) for k, v in attrs.items()]; sys.modules[name] = m
sys.path.insert(0, "src")

import numpy as np
from calli.storage.db import *
from calli.synthesis.rewrite import REWRITE_MODEL, build_rewrite_prompt, recent_context, rewrite_question
from calli.synthesis.synthesize import SYSTEM_PROMPT, build_user_prompt, synthesize_answer

MODEL = "specter2"
dim = 768


class FakeClient:
    """Stands in for anthropic.Anthropic(): records calls, returns canned text or raises."""
    def __init__(self, text="", error=None):
        self.calls, self.text, self.error = [], text, error
        self.messages = types.SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return types.SimpleNamespace(content=[types.SimpleNamespace(text=self.text)])


def fresh_db(path):
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(path + suffix):
            os.remove(path + suffix)
    conn = get_connection(path); init_db(conn)
    return conn


TURNS = [
    {"question": "How do diffusion models work?", "answer": "They add noise then learn to reverse it. " * 40, "cited_paper_ids": []},
    {"question": "What is latent diffusion?", "answer": "Diffusion in a compressed latent space.", "cited_paper_ids": []},
]

# ---- 1. No history => no API call, question untouched ----------------------
client = FakeClient("SHOULD NOT BE USED")
assert rewrite_question("What are its limitations?", [], client=client) == "What are its limitations?"
assert client.calls == []
print("1. no history -> unchanged, zero API calls")

# ---- 2. With history: one call, right prompt, cleaned output ---------------
client = FakeClient('  "What are the limitations of latent diffusion models?"  \nextra line ignored')
out = rewrite_question("What are its limitations?", TURNS, ["Paper One", "Paper Two"], client=client)
assert out == "What are the limitations of latent diffusion models?", out
assert len(client.calls) == 1
call = client.calls[0]
assert call["model"] == REWRITE_MODEL and "haiku" in call["model"]
prompt = call["messages"][0]["content"]
assert "Q1: How do diffusion models work?" in prompt and "Q2: What is latent diffusion?" in prompt
assert "1. Paper One" in prompt and "2. Paper Two" in prompt, "numbered titles let 'the second paper' be resolved"
assert prompt.rstrip().endswith("Latest message to rewrite:\nWhat are its limitations?")
assert "..." in prompt and len(prompt) < 2500, "long earlier answers must be truncated"
print("2. rewrite OK (prompt has turns + numbered titles, long answers truncated, output cleaned)")

# ---- 3. Failure modes fall back to the user's own wording ------------------
for label, bad in [("API error", FakeClient(error=RuntimeError("boom"))),
                   ("empty output", FakeClient("   ")),
                   ("runaway output", FakeClient("x" * 400))]:
    assert rewrite_question("What are its limitations?", TURNS, client=bad) == "What are its limitations?", label
print("3. fail-safe OK (API error / empty / overlong output all fall back to original)")

# ---- 4. History in the synthesis prompt; unchanged when there is none ------
papers = [{"arxiv_id": "1", "title": "T", "abstract": "A"}]
without = build_user_prompt("Q?", papers)
assert without.startswith("Question: Q?"), "no-history prompt must be identical to the pre-follow-up format"
with_hist = build_user_prompt("Q?", papers, TURNS)
assert with_hist.index("Earlier in this conversation") < with_hist.index("Question: Q?")
assert "Q: What is latent diffusion?" in with_hist and "..." in with_hist
assert "Earlier conversation" in SYSTEM_PROMPT or "earlier conversation" in SYSTEM_PROMPT
client = FakeClient("an answer")
assert synthesize_answer("Q?", papers, history=TURNS, client=client) == "an answer"
assert "Earlier in this conversation" in client.calls[0]["messages"][0]["content"]
print("4. synthesis OK (history included as context; no-history prompt unchanged)")

# ---- 5. recent_context: last N turns + titles in the order the user saw them
conn = fresh_db("t_ctx.db")
for i in range(6):
    conn.execute("INSERT INTO papers (arxiv_id,title,abstract,primary_category,published,updated,pdf_url,abs_url) VALUES (?,?,?,'cs.LG','2020','2020','x','y')", (f"p{i}", f"Title {i}", "abs"))
conn.commit()
pid = get_or_create_project(conn, "proj")
assert recent_context(conn, pid) == ([], [])
for n in range(5):
    add_turn(conn, pid, f"question {n}", f"answer {n}", ["p3", "p1", "p5", "missing-id"] if n == 4 else ["p0"])
turns, titles = recent_context(conn, pid)
assert [t["question"] for t in turns] == ["question 2", "question 3", "question 4"], "last 3, oldest first"
assert titles == ["Title 3", "Title 1", "Title 5"], f"order must match what the user saw, unknown ids skipped: {titles}"
conn.close()
print("5. recent_context OK (last 3 turns, titles in shown order, missing ids skipped)")

# ---- 6. End to end through scripts/ask.py main() ---------------------------
rng = np.random.default_rng(10)
dirs = [rng.normal(size=dim) for _ in range(3)]; dirs = [v / np.linalg.norm(v) for v in dirs]
topic_a = rng.normal(size=dim) * 0.8
others = [rng.normal(size=dim) * 0.8 for _ in range(15)]
def make_vec(topic):
    w = rng.normal(size=3) * 6
    return (sum(wi * di for wi, di in zip(w, dirs)) + topic + rng.normal(size=dim) * 0.1).astype(np.float32)

conn = fresh_db("t_cli.db")
for i in range(30):
    conn.execute("INSERT INTO papers (arxiv_id,title,abstract,primary_category,published,updated,pdf_url,abs_url) VALUES (?,?,?,'cs.LG','2020','2020','x','y')", (f"a{i}", f"Diffusion paper {i}", "diffusion models denoising"))
    upsert_embedding(conn, f"a{i}", MODEL, make_vec(topic_a))
for i in range(60):
    conn.execute("INSERT INTO papers (arxiv_id,title,abstract,primary_category,published,updated,pdf_url,abs_url) VALUES (?,?,?,'cs.LG','2020','2020','x','y')", (f"b{i}", f"Other paper {i}", "unrelated"))
    upsert_embedding(conn, f"b{i}", MODEL, make_vec(others[i % 15]))
conn.commit(); conn.close()

FIRST = "how do diffusion models work?"
VAGUE = "what are its limitations?"
STANDALONE = "What are the limitations of diffusion models?"
vectors = {FIRST: make_vec(topic_a), STANDALONE: make_vec(topic_a), VAGUE: make_vec(others[3])}  # vague text embeds to junk

spec = importlib.util.spec_from_file_location("ask_script", "scripts/ask.py")
ask_script = importlib.util.module_from_spec(spec); spec.loader.exec_module(ask_script)

embedded, rewrites, syntheses = [], [], []
class FakeEmbedder:
    def embed_query(self, text):
        embedded.append(text); return vectors[text]
def fake_rewrite(question, turns, titles=None, **kw):
    rewrites.append((question, list(turns), list(titles or []))); return STANDALONE
def fake_synth(question, papers, history=None, **kw):
    syntheses.append((question, list(history or []))); return f"ANSWER to: {question}"
ask_script.Specter2Embedder, ask_script.rewrite_question, ask_script.synthesize_answer = FakeEmbedder, fake_rewrite, fake_synth
os.environ["ANTHROPIC_API_KEY"] = "fake-key-for-test"

def run(*words, flags=()):
    sys.argv = ["ask.py", *words, "--db-path", "t_cli.db", *flags]
    ask_script.main()

def turns_in_db():
    c = get_connection("t_cli.db"); r = get_project_turns(c, get_project_by_name(c, "proj")); c.close(); return r

import contextlib, io
def quiet(*a, **k):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        run(*a, **k)
    return buf.getvalue()

# Run 1: first question in a project - nothing to rewrite
quiet(*FIRST.split(), flags=("--project", "proj"))
assert rewrites == [] and embedded == [FIRST]
assert syntheses[-1] == (FIRST, []) and len(turns_in_db()) == 1
first_ids = turns_in_db()[0]["cited_paper_ids"]
print("6a. first question: no rewrite call, history empty, turn saved")

# Run 2: the follow-up
out = quiet(*VAGUE.split(), flags=("--project", "proj"))
assert len(rewrites) == 1
rq, rturns, rtitles = rewrites[0]
assert rq == VAGUE and len(rturns) == 1 and rturns[0]["question"] == FIRST
assert rtitles == [f"Diffusion paper {pid[1:]}" for pid in first_ids], "rewriter sees the titles shown last time, in order"
assert embedded[-1] == STANDALONE, "search must use the REWRITTEN question, not the vague one"
assert VAGUE not in embedded
assert syntheses[-1][0] == STANDALONE and len(syntheses[-1][1]) == 1, "synthesis gets standalone question + history"
saved = turns_in_db()
assert len(saved) == 2 and saved[1]["question"] == VAGUE, "history keeps the user's ORIGINAL wording"
assert f'Follow-up rewritten as: "{STANDALONE}"' in out
print("6b. follow-up: rewritten, searched as standalone, synthesis sees history, original wording saved")

# Run 3: --no-rewrite searches with the exact words
n_rewrites = len(rewrites)
quiet(*VAGUE.split(), flags=("--project", "proj", "--no-rewrite"))
assert len(rewrites) == n_rewrites and embedded[-1] == VAGUE
print("6c. --no-rewrite: exact wording searched, no rewrite call")

# Run 4: --no-synthesis means NO LLM calls at all, and no turn saved
n_syn, n_turns = len(syntheses), len(turns_in_db())
quiet(*FIRST.split(), flags=("--project", "proj", "--no-synthesis"))
assert len(rewrites) == n_rewrites and len(syntheses) == n_syn and len(turns_in_db()) == n_turns
print("6d. --no-synthesis: zero LLM calls, no turn saved")

# Run 5: no --project => no history is ever read
quiet(*FIRST.split())
assert len(rewrites) == n_rewrites and syntheses[-1][1] == []
print("6e. no --project: no history read, no rewrite")

for f in os.listdir("."):
    if f.startswith("t_") and ".db" in f:
        os.remove(f)
print("\nALL FOLLOW-UP TESTS PASSED")