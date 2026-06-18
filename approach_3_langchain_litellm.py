"""Approach 3 — `langchain-litellm` (`ChatLiteLLM`).

Best for: apps already in the LangChain/LangGraph ecosystem. ChatLiteLLM is a standard
LangChain chat model, so it is traced AUTOMATICALLY when LANGSMITH_TRACING=true — no
@traceable and no callback wiring. You also get token usage on AIMessage.usage_metadata
and full interop with chains, agents, tools, and structured output.

Best practices applied (see README for sources):
  - Tracing is automatic for LangChain runnables; just set the env vars.
  - Attach tags + metadata via the invoke config so traces are filterable.

    uv run approach_3_langchain_litellm.py
"""

from dotenv import load_dotenv
from langchain_litellm import ChatLiteLLM

load_dotenv()

MODEL = "gpt-4o-mini"  # any LiteLLM model string, e.g. "anthropic/claude-sonnet-4-6"


def main():
    llm = ChatLiteLLM(model=MODEL, temperature=0.2)

    response = llm.invoke(
        "Explain observability in LLM systems in two sentences.",
        config={
            "tags": ["demo", "langchain-litellm"],
            "metadata": {"environment": "demo", "approach": "langchain-litellm"},
        },
    )

    print(response.content)
    print("\nToken usage:", response.usage_metadata)
    print("✓ See the trace at https://smith.langchain.com")


if __name__ == "__main__":
    main()
