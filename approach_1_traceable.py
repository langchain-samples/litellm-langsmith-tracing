"""Approach 1 — LangSmith SDK (`@traceable`).

Best for: synchronous scripts and tracing your own application logic (multi-step
pipelines, pre/post-processing) around the model call. No event loop required.

Best practices applied (see README for sources):
  - run_type="llm" so LangSmith renders a real LLM span (messages, tokens, latency).
  - LiteLLM returns an OpenAI-shaped response → token counts are parsed automatically.
  - ls_provider + ls_model_name set on the run for cost attribution and Playground.

    uv run approach_1_traceable.py
"""

import langsmith as ls
from dotenv import load_dotenv
from langsmith import traceable
from litellm import completion

load_dotenv()

MODEL = "gpt-4o-mini"  # any LiteLLM model string, e.g. "anthropic/claude-sonnet-4-6"


@traceable(run_type="llm", name="LiteLLM Chat Completion")
def chat(messages, model=MODEL):
    response = completion(model=model, messages=messages)

    # Tag provider + model so LangSmith can attribute cost and open the Playground.
    run = ls.get_current_run_tree()
    if run is not None:
        hidden = getattr(response, "_hidden_params", {}) or {}
        run.metadata["ls_provider"] = hidden.get("custom_llm_provider") or model.split("/")[0]
        run.metadata["ls_model_name"] = response.get("model", model)

    return response  # full OpenAI-shaped response → token usage renders automatically


if __name__ == "__main__":
    messages = [{"role": "user", "content": "Explain observability in LLM systems in two sentences."}]
    response = chat(messages)
    print(response["choices"][0]["message"]["content"])
    print("\n✓ See the trace at https://smith.langchain.com")
