"""
crew/llm_config.py

Provides get_llm() — a CrewAI-compatible LLM object backed by Groq Cloud.

Tries crewai.LLM first (crewai >= 0.63), falls back to LangChain ChatGroq
so the project works regardless of which crewai version is installed.
"""

import os
import logging
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

_GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
_GROQ_MODEL   = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")


def get_llm(model_name: str | None = None):
    """
    Return a CrewAI-compatible LLM object using Groq Cloud.
    Allows overriding the model for fallback scenarios.
    """
    if not _GROQ_API_KEY:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. "
            "Add it to your .env file:\n  GROQ_API_KEY=gsk_xxxxxxxxxxxx"
        )

    selected_model = model_name or _GROQ_MODEL

    # ── Strategy 1: crewai.LLM (crewai >= 0.63) ───────────────────────────
    try:
        from crewai import LLM
        llm = LLM(
            model=f"groq/{selected_model}",
            api_key=_GROQ_API_KEY,
            temperature=0.1,
        )
        logger.info(f"LLM initialised via crewai.LLM: groq/{selected_model}")
        return llm
    except Exception as e1:
        logger.warning(f"crewai.LLM failed ({e1}), trying LangChain fallback...")

    # ── Strategy 2: LangChain ChatGroq ────────────────────────────────────
    try:
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            model=selected_model,
            groq_api_key=_GROQ_API_KEY,
            temperature=0.1,
        )
        logger.info(f"LLM initialised via langchain_groq.ChatGroq: {selected_model}")
        return llm
    except Exception as e2:
        logger.warning(f"ChatGroq fallback failed ({e2}), trying litellm...")

    # ── Strategy 3: raw litellm wrapper ───────────────────────────────────
    try:
        from langchain_community.chat_models import ChatLiteLLM
        os.environ["GROQ_API_KEY"] = _GROQ_API_KEY
        llm = ChatLiteLLM(
            model=f"groq/{selected_model}",
            temperature=0.1,
        )
        logger.info(f"LLM initialised via ChatLiteLLM: groq/{selected_model}")
        return llm
    except Exception as e3:
        raise RuntimeError(
            f"All LLM initialisation strategies failed.\n"
            f"  crewai.LLM:    {e1}\n"
            f"  ChatGroq:      {e2}\n"
            f"  ChatLiteLLM:   {e3}\n\n"
            f"Make sure one of these is installed:\n"
            f"  pip install langchain-groq\n"
            f"  pip install crewai>=0.63\n"
        )