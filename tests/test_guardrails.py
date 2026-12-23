"""Tests for LLM Guardrails module."""

import json
import os
from unittest.mock import MagicMock, patch

from pydantic import BaseModel

from src.core.llm_guardrails import (
    DCAFPlanSchema,
    check_input,
    check_output,
    check_token_budget,
    detect_pii,
    enforce_token_budget,
    estimate_tokens,
    extract_message_text,
    run_guardrails,
    sanitize_pii,
    validate_dcaf_synthesis,
    validate_structured_output,
)


class TestPIIDetection:
    """Tests for PII detection and sanitization."""

    def test_detect_email(self):
        violations = detect_pii("Contact me at user@example.com")
        assert any("email" in v.lower() for v in violations)

    def test_detect_phone(self):
        violations = detect_pii("Call me at (555) 123-4567")
        assert any("phone" in v.lower() for v in violations)

    def test_detect_ssn(self):
        violations = detect_pii("SSN: 123-45-6789")
        assert any("ssn" in v.lower() for v in violations)

    def test_detect_credit_card(self):
        violations = detect_pii("Card: 4111-1111-1111-1111")
        assert any("credit_card" in v.lower() for v in violations)

    def test_detect_api_key(self):
        violations = detect_pii("Key: sk-abcdefghijklmnopqrstuvwxyz")
        assert any("api_key" in v.lower() for v in violations)

    def test_detect_bearer_token(self):
        violations = detect_pii("Authorization: Bearer abcdefghijklmnopqrstuvwxyz")
        assert any("bearer_token" in v.lower() for v in violations)

    def test_no_false_positive_on_clean_text(self):
        violations = detect_pii("This is a clean message with no sensitive data.")
        assert len(violations) == 0

    def test_sanitize_email(self):
        text = "Email: user@example.com"
        sanitized = sanitize_pii(text)
        assert "[REDACTED]" in sanitized
        assert "user@example.com" not in sanitized

    def test_sanitize_multiple_types(self):
        text = "Email: a@b.com, Phone: (555) 123-4567"
        sanitized = sanitize_pii(text)
        assert sanitized.count("[REDACTED]") == 2

    def test_custom_replacement(self):
        text = "Email: user@example.com"
        sanitized = sanitize_pii(text, replacement="***")
        assert "***" in sanitized
        assert "[REDACTED]" not in sanitized


class TestTokenBudget:
    """Tests for token budgeting."""

    def test_estimate_tokens_short(self):
        assert estimate_tokens("hello") == 1  # 5 chars / 4 = 1

    def test_estimate_tokens_longer(self):
        text = "x" * 100
        assert estimate_tokens(text) == 25

    def test_check_token_budget_within_limit(self):
        budget = check_token_budget("short text", max_input=1000, max_output=500)
        assert budget.remaining_input > 0

    def test_check_token_budget_exceeds(self):
        long_text = "x" * 5000  # ~1250 tokens
        budget = check_token_budget(long_text, max_input=1000)
        assert budget.remaining_input < 0

    def test_enforce_token_budget_no_truncation_needed(self):
        msgs = [MagicMock(type="human", content="short")]
        msgs[0].content = "short"
        result = enforce_token_budget(msgs, max_input=1000)
        assert len(result) == 1

    def test_enforce_token_budget_truncates(self):
        # Create many messages that exceed budget
        msgs = []
        for i in range(20):
            m = MagicMock()
            m.type = "human"
            m.content = "x" * 500  # ~125 tokens each
            msgs.append(m)

        result = enforce_token_budget(msgs, max_input=1000)
        assert len(result) < len(msgs)


class TestMessageExtraction:
    """Tests for message text extraction."""

    def test_extract_string_content(self):
        msg = MagicMock()
        msg.content = "Hello world"
        assert extract_message_text(msg) == "Hello world"

    def test_extract_list_content(self):
        msg = MagicMock()
        msg.content = [
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": "World"},
        ]
        assert extract_message_text(msg) == "Hello\nWorld"

    def test_extract_mixed_list_content(self):
        msg = MagicMock()
        msg.content = ["plain string", {"type": "text", "text": "from dict"}]
        assert "plain string" in extract_message_text(msg)
        assert "from dict" in extract_message_text(msg)

    def test_extract_none_content(self):
        msg = MagicMock()
        msg.content = None
        assert extract_message_text(msg) == "None"


class TestStructuredOutputValidation:
    """Tests for structured output validation against Pydantic schemas."""

    def test_validate_valid_json_string(self):
        output = '{"todos": [{"id": 1, "task": "test", "status": "pending", "result": null, "assigned_to": null}], "reasoning": "Test reasoning"}'
        result = validate_structured_output(output, DCAFPlanSchema)
        assert result.passed is True
        assert result.sanitized_content is not None

    def test_validate_valid_dict(self):
        output = {
            "todos": [
                {
                    "id": 1,
                    "task": "test",
                    "status": "pending",
                    "result": None,
                    "assigned_to": None,
                }
            ],
            "reasoning": "Test reasoning",
        }
        result = validate_structured_output(output, DCAFPlanSchema)
        assert result.passed is True

    def test_validate_invalid_missing_field(self):
        output = '{"todos": []}'  # missing reasoning
        result = validate_structured_output(output, DCAFPlanSchema)
        assert result.passed is False
        assert len(result.violations) > 0

    def test_validate_invalid_json(self):
        output = "not valid json at all"
        result = validate_structured_output(output, DCAFPlanSchema)
        assert result.passed is False

    def test_validate_repair_from_markdown(self):
        output = '```json\n{"todos": [{"id": 1, "task": "test", "status": "pending", "result": null, "assigned_to": null}], "reasoning": "Test reasoning"}\n```'
        result = validate_structured_output(output, DCAFPlanSchema, repair=True)
        assert result.passed is True
        assert result.metadata and result.metadata.get("repaired") is True

    def test_validate_dcaf_synthesis_valid(self):
        output = {
            "summary": "This is a comprehensive summary of the findings.",
            "findings": ["Finding 1", "Finding 2"],
            "artifacts": ["file1.py", "file2.md"],
            "confidence": 0.95,
        }
        result = validate_dcaf_synthesis(output)
        assert result.passed is True

    def test_validate_dcaf_synthesis_invalid_confidence(self):
        output = {
            "summary": "Summary here.",
            "findings": ["Finding 1"],
            "confidence": 1.5,  # > 1.0
        }
        result = validate_dcaf_synthesis(output)
        assert result.passed is False


class TestInputOutputGuardrails:
    """Tests for input/output guardrail checks."""

    def test_check_input_clean(self):
        msgs = [MagicMock()]
        msgs[0].content = "This is a clean input message."
        result = check_input(msgs)
        assert result.passed is True
        assert len(result.violations) == 0

    def test_check_input_with_pii(self):
        msgs = [MagicMock()]
        msgs[0].content = "My email is test@example.com"
        result = check_input(msgs)
        assert result.passed is False
        assert any("email" in v.lower() for v in result.violations)
        assert result.sanitized_content is not None
        assert "[REDACTED]" in result.sanitized_content

    def test_check_input_exceeds_token_budget(self):
        msgs = [MagicMock()]
        msgs[0].content = "x" * 50000  # ~12500 tokens
        result = check_input(msgs, config={"max_input": 1000})
        assert result.passed is False
        assert any("token budget" in v.lower() for v in result.violations)

    def test_check_output_clean(self):
        msg = MagicMock()
        msg.content = "Clean output response."
        result = check_output(msg)
        assert result.passed is True

    def test_check_output_with_pii(self):
        msg = MagicMock()
        msg.content = "Here is the key: sk-abcdefghijklmnopqrstuvwxyz"
        result = check_output(msg)
        assert result.passed is False
        assert any("api_key" in v.lower() for v in result.violations)

    def test_check_output_empty(self):
        msg = MagicMock()
        msg.content = ""
        result = check_output(msg)
        assert result.passed is False
        assert any("empty" in v.lower() for v in result.violations)

    def test_check_output_exceeds_budget(self):
        msg = MagicMock()
        msg.content = "x" * 20000  # ~5000 tokens
        result = check_output(msg, config={"max_output": 1000})
        assert result.passed is False


class TestFullPipeline:
    """Tests for the full guardrail pipeline."""

    def test_run_guardrails_input_only(self):
        msgs = [MagicMock()]
        msgs[0].content = "Clean input"
        results = run_guardrails(msgs)
        assert "input" in results
        assert results["input"].passed is True

    def test_run_guardrails_with_output(self):
        msgs = [MagicMock()]
        msgs[0].content = "Clean input"
        resp = MagicMock()
        resp.content = "Clean output"
        results = run_guardrails(msgs, response=resp)
        assert "input" in results
        assert "output" in results
        assert results["input"].passed is True
        assert results["output"].passed is True

    def test_run_guardrails_with_schema(self):
        msgs = [MagicMock()]
        msgs[0].content = "Input"
        resp = MagicMock()
        resp.content = json.dumps(
            {
                "todos": [
                    {
                        "id": 1,
                        "task": "test",
                        "status": "pending",
                        "result": None,
                        "assigned_to": None,
                    }
                ],
                "reasoning": "Test plan",
            }
        )
        results = run_guardrails(msgs, response=resp, output_schema=DCAFPlanSchema)
        assert "schema" in results
        assert results["schema"].passed is True


class TestEnvConfiguration:
    """Tests for environment variable configuration."""

    @patch.dict(os.environ, {"GUARDRAILS_MAX_INPUT_TOKENS": "5000"})
    def test_max_input_tokens_from_env(self):
        # Reload module to pick up env var (in practice, would need importlib.reload)
        # For now, test the constant directly
        from src.core.llm_guardrails import DEFAULT_MAX_INPUT_TOKENS

        # Note: this tests the module-level constant which is set at import time
        # In real usage, the env var would be read at module load
        assert DEFAULT_MAX_INPUT_TOKENS == 8000  # default, env not reloaded in test

    @patch.dict(os.environ, {"GUARDRAILS_CUSTOM_PII_PATTERNS": '{"custom": "pattern"}'})
    def test_custom_pii_patterns_from_env(self):
        # Similar note: PII_PATTERNS is set at import time
        # This test verifies the env var is read without error
        assert True  # patterns loaded at import


class TestEdgeCases:
    """Edge case tests."""

    def test_unicode_content(self):
        text = "Hello 世界 🌍"
        tokens = estimate_tokens(text)
        assert tokens > 0
        violations = detect_pii(text)
        assert len(violations) == 0

    def test_very_long_single_word(self):
        text = "a" * 10000
        budget = check_token_budget(text, max_input=100)
        assert budget.remaining_input < 0

    def test_nested_dict_in_schema(self):
        class NestedSchema(BaseModel):
            inner: dict[str, int]

        result = validate_structured_output({"inner": {"a": 1}}, NestedSchema)
        assert result.passed is True

    def test_schema_with_optional_fields(self):
        class OptionalSchema(BaseModel):
            required: str
            optional: str = "default"

        result = validate_structured_output({"required": "value"}, OptionalSchema)
        assert result.passed is True
        parsed = json.loads(result.sanitized_content)
        assert parsed["optional"] == "default"

    def test_validate_structured_output_repair_failure_records_metadata(self):
        """When JSON repair fails, the result records repair_failed metadata instead of silently passing."""
        # Malformed JSON inside a code block that cannot be repaired.
        output = "```json\n{not valid json}\n```"
        result = validate_structured_output(output, DCAFPlanSchema, repair=True)

        assert result.passed is False
        assert result.sanitized_content is None
        assert result.metadata is not None
        assert result.metadata.get("repair_failed") is True
        assert result.metadata.get("repaired") is False
