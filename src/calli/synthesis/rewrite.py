"""Turn a vague follow-up into a standalone search question.

A follow-up like "what are its limitations?" has almost nothing for embedding
or keyword search to match - "its" only means something given the previous
turns. So before searching, a cheap LLM call rewrites it using the project's
recent history into a self-contained question, e.g. "What are the limitations
of latent diffusion models for MRI prediction?". That rewritten question is
what gets searched; the user's original wording is still what gets saved.

The rewrite is deliberately fail-safe: if the call errors, or returns
something unusable, the original question is used unchanged, so a follow-up
feature can never make a question that used to work stop working.
"""
from __future__ import annotations

import sqlite3

import anthropic

from calli.storage.db import get_papers_by_ids, get_project_turns

# Cheap and fast; this is a tiny rewriting task, not deep reasoning.
REWRITE_MODEL = "claude-haiku-4-5-20251001"

N_TURNS = 3            # how many recent turns the rewriter (and synthesis) see
ANSWER_SNIPPET = 500   # chars of each earlier answer shown to the rewriter
MAX_REWRITE_CHARS = 300

REWRITE_SYSTEM_PROMPT = """You rewrite the latest message in a research conversation \
into ONE standalone search question.

The rewritten question will be used to search a database of academic paper abstracts, \
so it must name the specific topic and key technical terms, and must not contain \
unresolved references such as "it", "its", "that method", "the second paper", or "this". \
Use the earlier conversation to resolve them. If the user refers to a numbered paper \
("the second paper"), use the numbered list of papers they were shown.

Rules:
- If the latest message is already self-contained, return it unchanged.
- If it is about a clearly different topic than the conversation, return it unchanged.
- Never answer the question, and never add facts that are not in the conversation.
- Output ONLY the rewritten question on a single line - no quotes, no preamble."""


def build_rewrite_prompt(question: str, turns: list[dict], last_turn_titles: list[str] | None = None) -> str:
    """Assemble what the rewriter sees. Split out so it can be tested without an API call."""
    lines = ["Conversation so far (oldest first):", ""]
    for i, turn in enumerate(turns, start=1):
        answer = turn["answer"].strip().replace("\n", " ")
        if len(answer) > ANSWER_SNIPPET:
            answer = answer[:ANSWER_SNIPPET].rstrip() + "..."
        lines.append(f"Q{i}: {turn['question']}")
        lines.append(f"A{i}: {answer}")
        lines.append("")

    if last_turn_titles:
        lines.append("Papers shown with the most recent answer, numbered in the order the user saw them:")
        for i, title in enumerate(last_turn_titles, start=1):
            lines.append(f"{i}. {title}")
        lines.append("")

    lines.append("Latest message to rewrite:")
    lines.append(question)
    return "\n".join(lines)


def rewrite_question(
    question: str,
    turns: list[dict],
    last_turn_titles: list[str] | None = None,
    model: str = REWRITE_MODEL,
    client: anthropic.Anthropic | None = None,
    max_tokens: int = 150,
) -> str:
    """Return a standalone version of `question`, or `question` itself when
    there's no history or anything goes wrong.
    """
    if not turns:
        return question  # first question in a project: nothing to resolve, no API call

    try:
        client = client or anthropic.Anthropic()
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=REWRITE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_rewrite_prompt(question, turns, last_turn_titles)}],
        )
        text = response.content[0].text
    except Exception as error:  # network, auth, rate limit, unexpected shape...
        print(f"(Couldn't rewrite the follow-up, using your wording as-is: {type(error).__name__})")
        return question

    rewritten = text.strip().splitlines()[0].strip().strip("\"'").strip() if text.strip() else ""
    if not rewritten or len(rewritten) > MAX_REWRITE_CHARS:
        return question
    return rewritten


def recent_context(conn: sqlite3.Connection, project_id: int, n_turns: int = N_TURNS) -> tuple[list[dict], list[str]]:
    """The project's last `n_turns` turns, plus the titles of the papers shown
    with the most recent one (in the order the user saw them).
    """
    turns = get_project_turns(conn, project_id)[-n_turns:]
    if not turns:
        return [], []

    paper_ids = turns[-1]["cited_paper_ids"]
    metadata = get_papers_by_ids(conn, paper_ids)
    titles = [metadata[pid]["title"] for pid in paper_ids if pid in metadata]
    return turns, titles