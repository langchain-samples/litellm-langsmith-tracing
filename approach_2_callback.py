"""Approach 2 — LiteLLM's built-in `langsmith` callback.

Best for: async services where you want LiteLLM itself to emit model-level logs,
including provider metadata and token usage, without wrapping every call site.

Best practices applied (see README for sources):
  - Don't also wrap these calls in @traceable — that double-traces (duplicate runs).
  - For short-lived scripts, flush immediately: langsmith_batch_size = 1, then a brief
    sleep so the background logger ships the trace before the process exits.

    uv run approach_2_callback.py
"""

import asyncio

import litellm
from dotenv import load_dotenv
from litellm import acompletion

load_dotenv()

MODEL = "gpt-4o-mini"  # any LiteLLM model string, e.g. "anthropic/claude-sonnet-4-6"

# Route successful LiteLLM calls straight to LangSmith.
litellm.success_callback = ["langsmith"]
# Short-lived script: send each trace immediately instead of waiting for a batch.
litellm.langsmith_batch_size = 1


async def main():
    response = await acompletion(
        model=MODEL,
        messages=[{"role": "user", "content": "Explain observability in LLM systems in two sentences."}],
    )
    print(response["choices"][0]["message"]["content"])

    # Give the background logger time to flush before the event loop closes.
    await asyncio.sleep(1)
    print("\n✓ See the trace at https://smith.langchain.com")


if __name__ == "__main__":
    asyncio.run(main())
