import json
from pathlib import Path
from typing import List, Dict, Any

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from .config import OPENAI_API_KEY, OPENAI_MODEL


def build_eval_chain():
    """Return an LLM we can use as a grader."""
    return ChatOpenAI(
        model=OPENAI_MODEL,
        openai_api_key=OPENAI_API_KEY,
        temperature=0
    )


def load_examples(path=None):
    # Default to a file sitting next to eval.py, regardless of cwd
    here = Path(__file__).parent
    examples_path = Path(path) if path else (here / "eval_examples.json")
    return json.loads(examples_path.read_text())



_GRADER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict evaluator of a BI assistant. "
     "Grade the assistant answer against the reference expectation. "
     "Focus on factual grounding, correctness, and usefulness. "
     "Return ONLY valid JSON."),
    ("human",
     """
QUERY:
{query}

ASSISTANT ANSWER:
{answer}

REFERENCE EXPECTATION:
{reference}

Return JSON:
{{
  "score": <1-5 integer>,
  "verdict": "<pass|borderline|fail>",
  "rationale": "<brief explanation>",
  "missing_or_wrong": ["<bullet>", "..."]
}}
""")
])


def run_evaluation(eval_llm, rag_fn, examples: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """
    examples: list of {query, reference}
    rag_fn: callable(query, session_id)->answer
    """
    results = []
    for ex in examples:
        pred = rag_fn(ex["query"], session_id="eval")

        grade = eval_llm.invoke(
            _GRADER_PROMPT.format(
                query=ex["query"],
                answer=pred,
                reference=ex["reference"],
            )
        ).content

        results.append({
            "query": ex["query"],
            "answer": pred,
            "reference": ex["reference"],
            "grade": grade,
        })

    return results
