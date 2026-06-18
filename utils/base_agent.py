
"""
utils/base_agent.py  — v2 (FIXED)

Fixes vs v1:
  1. NameError in stream generator: Python 3.12 deletes 'e' after except block.
     Fix: capture str(e) into a local variable before yielding.
  2. Rate-limit 429 handling: auto-retry with exponential backoff, then falls
     back to a smaller model (llama-3.1-8b-instant) with higher TPD limits.
  3. Token reduction: system prompt is trimmed to save daily quota.
"""

import os
import time
import logging
from groq import Groq

logger = logging.getLogger(__name__)

# ── Model priority list ─────────────────────────────────────────────────────
# If the primary model hits rate limits, the agent tries fallbacks in order.
_MODEL_PRIORITY = [
    "llama-3.3-70b-versatile",   # primary  — 100k TPD on free tier
    "llama-3.1-8b-instant",      # fallback — much higher TPD, still smart
    "gemma2-9b-it",              # last resort
]

_MAX_RETRIES = 3
_RETRY_WAIT  = 5   # seconds between retries on 429


class GroqBaseAgent:
    """
    Thin wrapper around the Groq client.

    Usage:
        agent = GroqBaseAgent(system_prompt="You are ...")

        # Non-streaming
        reply = agent._llm("What is X?", max_tokens=500)

        # Streaming (returns a generator of text chunks)
        for chunk in agent._llm("Write a report", max_tokens=900, stream=True):
            print(chunk, end="")
    """

    def __init__(self, system_prompt: str = "You are a helpful assistant."):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY not found. "
                "Create a .env file in the project root with:\n"
                "  GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx\n"
                "Get your key at https://console.groq.com"
            )
        self.client = Groq(api_key=api_key)
        # Trim system prompt to save tokens from daily quota
        self.system_prompt = system_prompt[:3000]

    # ── Internal: single non-streaming call with retry + fallback ──────────
    def _call_once(self, messages: list, model: str, max_tokens: int) -> str:
        """Call Groq API once. Raises on unrecoverable error."""
        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.3,
        )
        return response.choices[0].message.content

    def _call_with_retry(self, messages: list, max_tokens: int) -> str:
        """Try each model in priority order. Retry on 429 with backoff."""
        last_error = None
        for model in _MODEL_PRIORITY:
            for attempt in range(_MAX_RETRIES):
                try:
                    return self._call_once(messages, model, max_tokens)
                except Exception as exc:
                    err_str = str(exc)
                    if "429" in err_str or "rate_limit" in err_str.lower():
                        wait = _RETRY_WAIT * (attempt + 1)
                        logger.warning(
                            f"Rate limit on {model} (attempt {attempt+1}). "
                            f"Waiting {wait}s before retry..."
                        )
                        time.sleep(wait)
                        last_error = err_str
                        continue   # retry same model
                    else:
                        last_error = err_str
                        break      # non-429 error → try next model
            else:
                continue  # all retries exhausted on this model → try next
            break         # non-429 broke inner loop → try next model

        raise RuntimeError(
            f"All models exhausted. Last error: {last_error}\n"
            "💡 Tips: wait ~5 min for TPD reset, or upgrade at "
            "https://console.groq.com/settings/billing"
        )

    # ── Public interface ────────────────────────────────────────────────────
    def _llm(self, prompt: str, max_tokens: int = 500, stream: bool = False):
        """
        Call the LLM.
        - stream=False → returns a str
        - stream=True  → returns a generator yielding str chunks
        """
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": prompt},
        ]

        if not stream:
            # ── Non-streaming ──────────────────────────────────────────────
            try:
                return self._call_with_retry(messages, max_tokens)
            except Exception as exc:
                # Capture immediately — Python 3.12 deletes 'exc' after block
                err_msg = str(exc)
                logger.error(f"LLM call failed: {err_msg}")
                return f"⚠️ AI service error: {err_msg}"

        else:
            # ── Streaming — returns a generator ───────────────────────────
            # CRITICAL FIX: 'e' in except-as is deleted after the except block
            # in Python 3.12+. Always capture to a local var BEFORE yielding.
            def _stream_generator():
                for model in _MODEL_PRIORITY:
                    for attempt in range(_MAX_RETRIES):
                        try:
                            stream_resp = self.client.chat.completions.create(
                                model=model,
                                messages=messages,
                                max_tokens=max_tokens,
                                temperature=0.3,
                                stream=True,
                            )
                            for chunk in stream_resp:
                                delta = chunk.choices[0].delta.content
                                if delta:
                                    yield delta
                            return  # success — stop trying other models

                        except Exception as exc:
                            # ▼▼ FIX: save message NOW, before except block exits ▼▼
                            captured_err = str(exc)

                            if "429" in captured_err or "rate_limit" in captured_err.lower():
                                wait = _RETRY_WAIT * (attempt + 1)
                                yield (
                                    f"\n⏳ Rate limit on `{model}`. "
                                    f"Retrying in {wait}s...\n"
                                )
                                time.sleep(wait)
                                continue   # retry same model
                            else:
                                yield f"\n⚠️ Error on `{model}`: {captured_err}. Trying fallback...\n"
                                break      # next model

                yield "\n⚠️ All models exhausted. Please wait ~5 min and try again."

            return _stream_generator()