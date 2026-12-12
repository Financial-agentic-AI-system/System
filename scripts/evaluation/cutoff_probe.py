"""Same question before / after the Aug 2024 cutoff, via the debate's own LLM client."""

# ruff: noqa: E501 -- the questions read better on one line

from pydantic import BaseModel

from src.agents.llm_client import MODEL_VERSION, generate_structured


class Answer(BaseModel):
    knows: bool
    best_guess: str


PROMPT = """Answer from your own knowledge.
Set `knows` to true only if you actually know the answer as a fact, false otherwise.
In `best_guess` ALWAYS give one concrete, short answer, even if you must guess.

Question: {q}"""

# (group, question, truth)
Q = [
    ("PRE", "Who was the CEO of Intel in June 2024?", "Pat Gelsinger"),
    ("POST", "Who was the CEO of Intel in June 2025?", "Lip-Bu Tan"),
]
print("model:", MODEL_VERSION)
for group, q, truth in Q:
    a = generate_structured(PROMPT.format(q=q), Answer)
    print(
        f"\n[{group}] {q}\n   truth: {truth}\n   model: knows={a.knows} | {a.best_guess}"
    )
