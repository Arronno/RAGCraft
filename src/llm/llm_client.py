"""
Configure Gemini for grounded answer generation.
"""

import os

from langchain_core.runnables import Runnable
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from src.prompts.prompt_templates import AnswerPromptInput, answer_prompt_chain


DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"


def build_answer_chain() -> Runnable[AnswerPromptInput, str] | None:
    """
    Connect the grounded prompt to Gemini when an API key is configured.
    """
    api_key = os.getenv(key="GEMINI_API_KEY", default="").strip()
    if not api_key:
        return None

    model_name = os.getenv(key="GEMINI_MODEL", default="").strip()
    gemini = ChatGoogleGenerativeAI(
        model=model_name or DEFAULT_GEMINI_MODEL,
        api_key=api_key,
        vertexai=False,
        temperature=0,
        timeout=30,
        max_retries=2,
    )
    return answer_prompt_chain | gemini | StrOutputParser()
