"""
test_generation.py — Unit tests for prompt construction and answer generation.

Split into two classes:
  TestPromptConstruction — pure functions, no mocking needed, no API calls
  TestAnswerGenerator    — mocks the OpenAI client

Why test prompt construction separately?
  format_context() and build_prompt() are pure functions with no side effects.
  They're the most important functions in the RAG pipeline — a bug here means
  the LLM gets malformed input and produces bad answers.
  Testing them without any mocking is clean and fast.
"""

import pytest
from unittest.mock import MagicMock, patch

from app.rag.generation import (
    format_context,
    build_prompt,
    AnswerGenerator,
    SYSTEM_PROMPT,
)
from app.rag.vector_store import RetrievedChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_chunk(
    text: str,
    doc: str = "OS_Notes.pdf",
    page: int = 1,
    idx: int = 0,
    score: float = 0.9,
) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        document_name=doc,
        page_number=page,
        chunk_index=idx,
        similarity_score=score,
    )


# ---------------------------------------------------------------------------
# Tests: format_context
# ---------------------------------------------------------------------------

class TestFormatContext:

    def test_single_chunk_contains_source_label(self):
        chunk = make_chunk("A semaphore is an integer variable.", page=8)
        result = format_context([chunk])

        assert "OS_Notes.pdf" in result
        assert "Page 8" in result
        assert "A semaphore is an integer variable." in result

    def test_multiple_chunks_all_appear(self):
        chunks = [
            make_chunk("Semaphore text.", page=8),
            make_chunk("Mutex text.", page=6),
        ]
        result = format_context(chunks)

        assert "Semaphore text." in result
        assert "Mutex text." in result
        assert result.count("[Source:") == 2

    def test_chunk_order_preserved(self):
        """
        The first chunk (highest similarity) must appear first in the context.
        Order matters — LLMs give more weight to earlier context.
        """
        chunks = [
            make_chunk("First chunk.", page=1),
            make_chunk("Second chunk.", page=2),
            make_chunk("Third chunk.", page=3),
        ]
        result = format_context(chunks)

        pos_first = result.index("First chunk.")
        pos_second = result.index("Second chunk.")
        pos_third = result.index("Third chunk.")
        assert pos_first < pos_second < pos_third

    def test_empty_chunks_returns_no_context_message(self):
        result = format_context([])
        assert "No relevant context" in result

    def test_different_documents_both_labeled(self):
        chunks = [
            make_chunk("OS content.", doc="OS_Notes.pdf", page=3),
            make_chunk("DBMS content.", doc="DBMS_Notes.pdf", page=7),
        ]
        result = format_context(chunks)

        assert "OS_Notes.pdf" in result
        assert "DBMS_Notes.pdf" in result

    def test_chunk_text_is_stripped(self):
        """
        Leading/trailing whitespace in chunk text must be stripped.
        Chunks from the PDF parser can have stray newlines at boundaries.
        Whitespace in the prompt wastes tokens and can confuse the LLM.
        """
        chunk = make_chunk("  \n  Semaphore definition.  \n  ")
        result = format_context([chunk])

        # The content should appear without surrounding whitespace
        assert "Semaphore definition." in result
        # Should NOT have leading whitespace right after the source label newline
        lines = result.split("\n")
        content_lines = [l for l in lines if "Semaphore definition." in l]
        assert len(content_lines) > 0
        assert content_lines[0].startswith("Semaphore definition.")

    def test_chunks_separated_by_blank_line(self):
        """
        Chunks must be separated by a blank line so the LLM
        can clearly distinguish where one source ends and the next begins.
        """
        chunks = [
            make_chunk("First source text.", page=1),
            make_chunk("Second source text.", page=2),
        ]
        result = format_context(chunks)

        # A double newline between chunks is our separator
        assert "\n\n" in result

    def test_page_number_in_source_label(self):
        """Page number must appear numerically in the label, not as words."""
        chunk = make_chunk("Some text.", page=99)
        result = format_context([chunk])

        assert "99" in result

    def test_special_characters_in_text_preserved(self):
        """
        Technical documents contain special characters — code snippets,
        mathematical notation, angle brackets. These must pass through unchanged.
        """
        chunk = make_chunk("Signal: wait(S) { while S <= 0; S--; }", page=1)
        result = format_context([chunk])

        assert "wait(S)" in result
        assert "S--" in result


# ---------------------------------------------------------------------------
# Tests: build_prompt
# ---------------------------------------------------------------------------

class TestBuildPrompt:

    def test_prompt_contains_question(self):
        chunks = [make_chunk("Some relevant context.")]
        prompt = build_prompt("What is a mutex?", chunks)

        assert "What is a mutex?" in prompt

    def test_prompt_contains_context(self):
        chunks = [make_chunk("A mutex ensures mutual exclusion.")]
        prompt = build_prompt("What is a mutex?", chunks)

        assert "A mutex ensures mutual exclusion." in prompt

    def test_question_appears_after_context(self):
        """
        The context block must come before the question in the user message.
        This is the standard RAG prompt structure — context first, question last.
        """
        chunks = [make_chunk("Context text here.")]
        prompt = build_prompt("My question here?", chunks)

        ctx_pos = prompt.index("Context text here.")
        q_pos = prompt.index("My question here?")
        assert ctx_pos < q_pos, "Context must appear before the question"

    def test_empty_chunks_still_builds_valid_prompt(self):
        """
        Even with no chunks, the prompt must be well-formed.
        The LLM will respond that context is insufficient.
        """
        prompt = build_prompt("What is a mutex?", [])
        assert "What is a mutex?" in prompt
        assert "No relevant context" in prompt

    def test_prompt_contains_separator_between_context_and_question(self):
        """
        A visual separator between the context block and the question
        helps the LLM clearly identify where context ends and the
        question begins. Without it, the model may misread the boundary.
        """
        chunks = [make_chunk("Some context.")]
        prompt = build_prompt("My question?", chunks)

        # Our template uses "---" as a separator
        assert "---" in prompt

    def test_multiple_chunks_all_appear_in_prompt(self):
        """Every retrieved chunk must appear in the prompt — none dropped."""
        chunks = [
            make_chunk("Chunk A text.", page=1, idx=0),
            make_chunk("Chunk B text.", page=2, idx=1),
            make_chunk("Chunk C text.", page=3, idx=2),
        ]
        prompt = build_prompt("What is deadlock?", chunks)

        assert "Chunk A text." in prompt
        assert "Chunk B text." in prompt
        assert "Chunk C text." in prompt

    def test_whitespace_only_question_still_included(self):
        """
        build_prompt does not validate the question — that's the API layer's job.
        It should include whatever question string it receives.
        Validation responsibility belongs to the caller (api/query.py).
        """
        chunks = [make_chunk("Some context.")]
        prompt = build_prompt("   ", chunks)
        # The prompt is built — validation is not this function's concern
        assert isinstance(prompt, str)


# ---------------------------------------------------------------------------
# Tests: system prompt content
# ---------------------------------------------------------------------------

class TestSystemPrompt:

    def test_system_prompt_instructs_context_only(self):
        """The system prompt must explicitly constrain the LLM to context."""
        assert "ONLY" in SYSTEM_PROMPT or "only" in SYSTEM_PROMPT

    def test_system_prompt_instructs_to_admit_uncertainty(self):
        """The system prompt must tell the LLM to say when context is insufficient."""
        # Check for language that instructs honesty about knowledge gaps
        assert "not contain" in SYSTEM_PROMPT or "insufficient" in SYSTEM_PROMPT

    def test_system_prompt_is_non_empty(self):
        assert len(SYSTEM_PROMPT.strip()) > 100

    def test_system_prompt_forbids_outside_knowledge(self):
        """
        The system prompt must explicitly tell the LLM not to use
        its training knowledge to fill gaps. Without this, the LLM
        will confidently hallucinate when context is thin.
        """
        prompt_lower = SYSTEM_PROMPT.lower()
        # Check for language that restricts use of outside knowledge
        forbidden_phrases = ["training", "outside", "general", "do not use"]
        assert any(phrase in prompt_lower for phrase in forbidden_phrases), (
            "System prompt must explicitly forbid using outside/training knowledge"
        )

    def test_system_prompt_requests_source_attribution(self):
        """
        The system prompt should encourage the LLM to mention sources.
        This is what makes RAG answers verifiable — users can check the page.
        """
        prompt_lower = SYSTEM_PROMPT.lower()
        assert "document" in prompt_lower or "source" in prompt_lower or "page" in prompt_lower

    def test_system_prompt_handles_insufficient_context(self):
        """
        The system prompt must include specific language to use when
        context is insufficient. Vague instructions produce vague answers.
        """
        assert "do not" in SYSTEM_PROMPT.lower() or "do NOT" in SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Tests: AnswerGenerator (mocked OpenAI)
# ---------------------------------------------------------------------------

class TestAnswerGenerator:

    def _make_generator_and_mock(self):
        """Create AnswerGenerator with mocked OpenAI client."""
        with patch("app.rag.generation.settings") as ms, patch("openai.OpenAI") as MockOpenAI:
            ms.llm_provider = "openai"
            ms.openai_api_key = "fake"
            ms.llm_model = "gpt-4o-mini"
            mock_client = MagicMock()
            MockOpenAI.return_value = mock_client
            generator = AnswerGenerator()
        return generator, mock_client.chat.completions.create

    def _make_mock_response(self, content: str, finish_reason: str = "stop") -> MagicMock:
        """Build a mock ChatCompletion response object."""
        response = MagicMock()
        response.choices = [MagicMock()]
        response.choices[0].message.content = content
        response.choices[0].finish_reason = finish_reason
        return response

    def test_returns_answer_string(self):
        generator, mock_create = self._make_generator_and_mock()
        mock_create.return_value = self._make_mock_response(
            "A mutex ensures only one thread can access the resource."
        )

        chunks = [make_chunk("Mutex context here.")]
        answer = generator.generate("What is a mutex?", chunks)

        assert isinstance(answer, str)
        assert "mutex" in answer.lower()

    def test_calls_api_with_system_and_user_messages(self):
        """
        The API call must include both system and user messages.
        This verifies our two-message prompt structure.
        """
        generator, mock_create = self._make_generator_and_mock()
        mock_create.return_value = self._make_mock_response("Some answer.")

        generator.generate("What is a semaphore?", [make_chunk("Context.")])

        call_kwargs = mock_create.call_args.kwargs
        messages = call_kwargs["messages"]

        roles = [m["role"] for m in messages]
        assert "system" in roles
        assert "user" in roles

    def test_temperature_is_zero(self):
        """
        Temperature must be 0 for deterministic, grounded answers.
        Any other value would introduce randomness into factual responses.
        """
        generator, mock_create = self._make_generator_and_mock()
        mock_create.return_value = self._make_mock_response("Answer.")

        generator.generate("Question?", [make_chunk("Context.")])

        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs.get("temperature") == 0

    def test_handles_empty_chunks(self):
        """
        Empty chunks must not crash — the LLM should respond that
        context is insufficient.
        """
        generator, mock_create = self._make_generator_and_mock()
        mock_create.return_value = self._make_mock_response(
            "The provided documents do not contain enough information."
        )

        answer = generator.generate("What is a mutex?", chunks=[])

        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_truncation_warning_appended_on_length_finish(self):
        """If finish_reason is 'length', answer must include a truncation note."""
        generator, mock_create = self._make_generator_and_mock()
        mock_create.return_value = self._make_mock_response(
            "Partial answer that got cut off...",
            finish_reason="length",
        )

        answer = generator.generate("Long question?", [make_chunk("Context.")])

        assert "truncated" in answer.lower()

    def test_raises_on_empty_question(self):
        generator, _ = self._make_generator_and_mock()
        with pytest.raises(ValueError, match="empty"):
            generator.generate("", chunks=[])

    def test_rate_limit_raises_runtime_error(self):
        from openai import RateLimitError
        generator, mock_create = self._make_generator_and_mock()
        mock_create.side_effect = RateLimitError(
            message="Rate limit",
            response=MagicMock(status_code=429),
            body={},
        )
        with pytest.raises(RuntimeError, match="rate limit"):
            generator.generate("Question?", [make_chunk("Context.")])

    def test_api_timeout_raises_runtime_error(self):
        from openai import APITimeoutError
        generator, mock_create = self._make_generator_and_mock()
        mock_create.side_effect = APITimeoutError(request=MagicMock())

        with pytest.raises(RuntimeError, match="timed out"):
            generator.generate("Question?", [make_chunk("Context.")])

    def test_generic_api_error_raises_runtime_error(self):
        """
        Any OpenAI APIError not caught by the specific handlers
        must still be wrapped in RuntimeError with context.
        """
        from openai import APIError
        generator, mock_create = self._make_generator_and_mock()
        mock_create.side_effect = APIError(
            message="Internal server error",
            request=MagicMock(),
            body={},
        )
        with pytest.raises(RuntimeError, match="API error"):
            generator.generate("Question?", [make_chunk("Context.")])

    def test_correct_llm_model_used_in_api_call(self):
        """
        The API call must use the model name from settings, not a hardcoded string.
        If settings change (e.g. upgrade to gpt-4o), the call must reflect it.
        """
        from app.config import settings
        generator, mock_create = self._make_generator_and_mock()
        mock_create.return_value = self._make_mock_response("Answer.")

        generator.generate("Question?", [make_chunk("Context.")])

        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs["model"] == settings.llm_model

    def test_system_message_content_is_system_prompt_constant(self):
        """
        The system message sent to OpenAI must be exactly SYSTEM_PROMPT.
        If someone edits SYSTEM_PROMPT, the API call must reflect the change.
        """
        generator, mock_create = self._make_generator_and_mock()
        mock_create.return_value = self._make_mock_response("Answer.")

        generator.generate("Question?", [make_chunk("Context.")])

        messages = mock_create.call_args.kwargs["messages"]
        system_messages = [m for m in messages if m["role"] == "system"]
        assert len(system_messages) == 1
        assert system_messages[0]["content"] == SYSTEM_PROMPT

    def test_question_appears_in_user_message(self):
        """
        The user's original question must appear verbatim in the user message.
        If the question gets dropped or transformed, the LLM answers the
        wrong thing.
        """
        generator, mock_create = self._make_generator_and_mock()
        mock_create.return_value = self._make_mock_response("Answer.")

        question = "How does virtual memory paging work?"
        generator.generate(question, [make_chunk("Context.")])

        messages = mock_create.call_args.kwargs["messages"]
        user_messages = [m for m in messages if m["role"] == "user"]
        assert len(user_messages) == 1
        assert question in user_messages[0]["content"]

    def test_all_chunk_texts_appear_in_user_message(self):
        """
        Every retrieved chunk must appear in the user message sent to the LLM.
        A chunk that's retrieved but not in the prompt is wasted work —
        and the LLM can't use information it never sees.
        """
        generator, mock_create = self._make_generator_and_mock()
        mock_create.return_value = self._make_mock_response("Answer.")

        chunks = [
            make_chunk("Virtual memory uses page tables.", page=1, idx=0),
            make_chunk("A page fault triggers disk I/O.", page=2, idx=1),
            make_chunk("TLB caches recent address translations.", page=3, idx=2),
        ]
        generator.generate("How does virtual memory work?", chunks)

        messages = mock_create.call_args.kwargs["messages"]
        user_content = next(m["content"] for m in messages if m["role"] == "user")

        assert "Virtual memory uses page tables." in user_content
        assert "A page fault triggers disk I/O." in user_content
        assert "TLB caches recent address translations." in user_content

    def test_none_content_returns_fallback_message(self):
        """
        If the OpenAI API returns None as the message content
        (edge case — can happen with content filtering), we must
        return a safe fallback string rather than crashing or
        returning None to the user.
        """
        generator, mock_create = self._make_generator_and_mock()
        mock_create.return_value = self._make_mock_response(
            content=None,  # type: ignore — testing defensive handling
            finish_reason="stop",
        )

        answer = generator.generate("Question?", [make_chunk("Context.")])

        assert isinstance(answer, str)
        assert len(answer) > 0  # Must return something, not an empty string

    def test_single_api_call_per_generate_invocation(self):
        """
        Each call to generate() must result in exactly one LLM API call.
        Multiple calls would mean paying for the same question twice.
        """
        generator, mock_create = self._make_generator_and_mock()
        mock_create.return_value = self._make_mock_response("Answer.")

        generator.generate("Question?", [make_chunk("Context.")])

        assert mock_create.call_count == 1
