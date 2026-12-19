"""
generation.py — Prompt construction and LLM answer generation.

Supports OpenAI (gpt-4o-mini) and Google Gemini (gemini-2.0-flash).
Uses google-genai SDK with default api_version (v1beta).
"""

import logging,time
from app.config import settings
from app.rag.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise technical assistant that answers questions \
using ONLY the context provided below.

Rules you must follow:
1. Base your answer exclusively on the provided context.
2. If the context contains enough information, give a clear and complete answer.
3. If the context does not contain enough information to answer the question, \
say explicitly: "The provided documents do not contain enough information to \
answer this question."
4. Do NOT use your general training knowledge to fill gaps.
5. When the context supports it, mention which document or page the \
information comes from.
6. Keep your answer focused and grounded. Do not speculate."""

CONTEXT_BLOCK_TEMPLATE = "[Source: {document_name}, Page {page_number}]\n{text}"

USER_MESSAGE_TEMPLATE = """Context:
{context_block}

---

Question: {question}

Answer based only on the context above:"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No relevant context was found in the uploaded documents."
    formatted = []
    for chunk in chunks:
        block = CONTEXT_BLOCK_TEMPLATE.format(
            document_name=chunk.document_name,
            page_number=chunk.page_number,
            text=chunk.text.strip(),
        )
        formatted.append(block)
    return "\n\n".join(formatted)


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    return USER_MESSAGE_TEMPLATE.format(
        context_block=format_context(chunks),
        question=question,
    )


class AnswerGenerator:

    def __init__(self):
        self._provider = settings.llm_provider.lower()

        if self._provider == "gemini":
            self._setup_gemini()
        else:
            self._setup_openai()

        logger.info(
            f"AnswerGenerator initialized: provider={self._provider}, "
            f"model={self._model}"
        )

    def _setup_openai(self):
        from openai import OpenAI
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = settings.llm_model

    def _setup_gemini(self):
        from google import genai
        from google.genai import types
        # Use default api_version (v1beta)
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._types = types
        self._model = settings.gemini_llm_model

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> str:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        user_message = build_prompt(question, chunks)

        if self._provider == "gemini":
            return self._generate_gemini(user_message)
        return self._generate_openai(user_message)

    def _generate_openai(self, user_message: str) -> str:
        from openai import APIError, RateLimitError, APITimeoutError
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_message},
                ],
                temperature=0,
                max_tokens=1024,
            )
        except RateLimitError as e:
            raise RuntimeError(f"OpenAI rate limit: {e}") from e
        except APITimeoutError as e:
            raise RuntimeError(f"OpenAI timeout: {e}") from e
        except APIError as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e

        finish_reason = response.choices[0].finish_reason
        answer = response.choices[0].message.content or ""
        if finish_reason == "length":
            answer += "\n\n[Note: Answer was truncated.]"
        if not answer.strip():
            answer = "The model returned an empty response. Please try again."
        return answer

    
    def _generate_gemini(self, user_message: str) -> str:
        max_retries = 3
        retryable_status_codes = {429, 500, 502, 503, 504}
    
        for attempt in range(max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=user_message,
                    config=self._types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0,
                        max_output_tokens=1024,
                    ),
                )
    
                answer = response.text or ""
    
                if not answer.strip():
                    answer = (
                        "The model returned an empty response. Please try again."
                    )
    
                return answer
    
            except Exception as e:
                status_code = (
                    getattr(e, "code", None)
                    or getattr(e, "status_code", None)
                )
    
                # Do not retry permanent errors such as invalid API keys.
                if status_code not in retryable_status_codes:
                    raise RuntimeError(
                        f"Gemini generation error: {e}"
                    ) from e
    
                if attempt == max_retries:
                    logger.error(
                        "Gemini API failed after %d attempts: %s",
                        max_retries + 1,
                        e,
                    )
                    raise RuntimeError(
                        f"Gemini temporarily unavailable after "
                        f"{max_retries + 1} attempts. Please try again later."
                    ) from e
    
                delay = 2 ** attempt
    
                logger.warning(
                    "Gemini returned status %s. Retry %d/%d in %d seconds.",
                    status_code,
                    attempt + 1,
                    max_retries,
                    delay,
                )
    
                time.sleep(delay)


    @property
    def model_name(self) -> str:
        return self._model
