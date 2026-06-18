"""Pipeline demo: a multi-step research assistant traced end-to-end in LangSmith.

The story for this demo:
  - LiteLLM gives you ONE API for every model provider.
  - LangSmith gives you ONE place to see what all of them are doing.

This builds a small research pipeline:

    research(question)
    ├── plan          -> break the question into sub-questions      (1 LLM call)
    ├── investigate   -> answer each sub-question                    (N LLM calls)
    └── synthesize    -> combine the findings into a final answer    (1 LLM call)

Every step is `@traceable`, so LangSmith shows the whole thing as a single nested
trace: latency per step, inputs/outputs at every level, token usage per call, and
which model/provider served each call. Swap any model string below to a different
provider (e.g. "anthropic/claude-sonnet-4-6") and the same trace shows calls fanning
out across providers — that is the LiteLLM + LangSmith pitch in one screen.

    uv run pipeline.py "How does LangSmith help teams debug LLM applications?"
"""

import json
import sys

import langsmith as ls
from dotenv import load_dotenv
from langsmith import traceable
from litellm import completion

load_dotenv()

# Both default to OpenAI so the demo runs with only OPENAI_API_KEY.
# Change PLANNER_MODEL or SYNTH_MODEL to e.g. "anthropic/claude-sonnet-4-6" to show
# cross-provider routing in a single LangSmith trace (set ANTHROPIC_API_KEY too).
PLANNER_MODEL = "gpt-4o-mini"
WORKER_MODEL = "gpt-4o-mini"
SYNTH_MODEL = "gpt-4o-mini"


@traceable(run_type="llm")
def call_model(messages, model, temperature=0.2):
    """Single LiteLLM call. Returned as an LLM span with messages + token usage."""
    response = completion(model=model, messages=messages, temperature=temperature)

    # Provider + model so LangSmith can attribute cost per call (each step may use a
    # different model/provider — that attribution is the whole point of the trace).
    run = ls.get_current_run_tree()
    if run is not None:
        hidden = getattr(response, "_hidden_params", {}) or {}
        run.metadata["ls_provider"] = hidden.get("custom_llm_provider") or model.split("/")[0]
        run.metadata["ls_model_name"] = response.get("model", model)

    return response


def _content(response):
    return response["choices"][0]["message"]["content"]


@traceable(run_type="chain")
def plan(question, n=3):
    """Break the question into focused sub-questions."""
    messages = [
        {
            "role": "system",
            "content": (
                f"Break the user's question into exactly {n} focused sub-questions "
                "that together cover it. Reply with a JSON array of strings only."
            ),
        },
        {"role": "user", "content": question},
    ]
    raw = _content(call_model(messages, model=PLANNER_MODEL))
    try:
        subquestions = json.loads(raw)
    except json.JSONDecodeError:
        # Demo code: if the model wraps JSON in prose, fall back to line splitting.
        subquestions = [line.strip("-* ") for line in raw.splitlines() if line.strip()]
    return subquestions[:n]


@traceable(run_type="chain")
def investigate(subquestion):
    """Answer one sub-question concisely."""
    messages = [
        {"role": "system", "content": "Answer the question in 2-3 sentences. Be concrete."},
        {"role": "user", "content": subquestion},
    ]
    return {"subquestion": subquestion, "finding": _content(call_model(messages, model=WORKER_MODEL))}


@traceable(run_type="chain")
def synthesize(question, findings):
    """Combine the findings into a single grounded answer."""
    notes = "\n\n".join(f"Q: {f['subquestion']}\nA: {f['finding']}" for f in findings)
    messages = [
        {"role": "system", "content": "Synthesize the research notes into one clear, well-structured answer."},
        {"role": "user", "content": f"Original question: {question}\n\nResearch notes:\n{notes}"},
    ]
    return _content(call_model(messages, model=SYNTH_MODEL))


@traceable(run_type="chain", name="Research Assistant")
def research(question):
    subquestions = plan(question)
    findings = [investigate(sq) for sq in subquestions]
    return synthesize(question, findings)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How does LangSmith help teams debug LLM applications?"
    print(f"\n  Question: {question}\n")
    answer = research(question)
    print(answer)
    print("\n  ✓ Open https://smith.langchain.com to see the nested trace.\n")
