"""A small streaming client for any OpenAI-compatible chat API."""
import json

import httpx

from . import config


class LLMError(RuntimeError):
    """A language-model problem, worded so it is safe to show."""


def configured() -> bool:
    return bool(config.LLM_BASE_URL and config.LLM_MODEL)


async def stream(messages: list[dict], max_tokens: int | None = None):
    if not configured():
        raise LLMError("The language model isn't set up yet.")
    body = {"model": config.LLM_MODEL, "messages": messages, "stream": True, "temperature": 0,
            "max_tokens": max_tokens or config.LLM_MAX_TOKENS}
    if config.LLM_REASONING_EFFORT:
        body["reasoning_effort"] = config.LLM_REASONING_EFFORT
    headers = {"Authorization": f"Bearer {config.LLM_API_KEY}"} if config.LLM_API_KEY else {}
    try:
        async with httpx.AsyncClient(timeout=config.LLM_TIMEOUT) as client:
            async with client.stream("POST", f"{config.LLM_BASE_URL}/chat/completions", json=body, headers=headers) as r:
                if r.status_code == 429:
                    raise LLMError("The language model has hit its usage limit. Try again in a minute.")
                if r.status_code != 200:
                    print("LLM error", r.status_code, (await r.aread())[:500])
                    raise LLMError("The language model returned an error.")
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    choices = json.loads(data).get("choices") or [{}]
                    text = (choices[0].get("delta") or {}).get("content")
                    if text:
                        yield text
    except httpx.HTTPError as exc:
        print("LLM connection error", repr(exc))
        raise LLMError("The language model couldn't be reached.") from exc
