"""LLM Guardrails for Deep Cognitive Agent Framework (DCAF).

Provides input/output validation, PII detection, token budgeting, and structured
output enforcement for all LLM calls in the framework.
"""

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

# =============================================================================
# Configuration (env-driven)
# =============================================================================

DEFAULT_MAX_INPUT_TOKENS = int(os.getenv("GUARDRAILS_MAX_INPUT_TOKENS", "8000"))
DEFAULT_MAX_OUTPUT_TOKENS = int(os.getenv("GUARDRAILS_MAX_OUTPUT_TOKENS", "4096"))
DEFAULT_PII_PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "phone": r"\b(?:\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    "api_key": r"\b(?:sk-|ghp_|gho_|ghu_|ghs_|ghr_)[A-Za-z0-9]{20,}\b",
    "bearer_token": r"Bearer\s+[A-Za-z0-9\-_]{20,}",
}
PII_PATTERNS = {**DEFAULT_PII_PATTERNS}
_custom_pii = os.getenv("GUARDRAILS_CUSTOM_PII_PATTERNS")
if _custom_pii:
    try:
        PII_PATTERNS.update(json.loads(_custom_pii))
    except json.JSONDecodeError:
        logger.warning(
            "GUARDRAILS_CUSTOM_PII_PATTERNS is not valid JSON; using defaults."
        )


# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class GuardrailResult:
    """Result of a guardrail check."""

    passed: bool
    violations: list[str]
    sanitized_content: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class TokenBudget:
    """Token budget tracking."""

    input_tokens: int
    output_tokens: int
    max_input: int
    max_output: int
    remaining_input: int
    remaining_output: int


# =============================================================================
# PII Detection
# =============================================================================


def detect_pii(text: str, patterns: dict[str, str] | None = None) -> list[str]:
    """Detect PII patterns in text. Returns list of violation descriptions."""
    patterns = patterns or PII_PATTERNS
    violations = []
    for name, pattern in patterns.items():
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            violations.append(f"PII detected ({name}): {len(matches)} occurrence(s)")
    return violations


def sanitize_pii(
    text: str, patterns: dict[str, str] | None = None, replacement: str = "[REDACTED]"
) -> str:
    """Redact PII patterns from text."""
    patterns = patterns or PII_PATTERNS
    sanitized = text
    for pattern in patterns.values():
        sanitized = re.sub(pattern, replacement, sanitized, flags=re.IGNORECASE)
    return sanitized


# =============================================================================
# Token Budgeting
# =============================================================================


def estimate_tokens(text: str) -> int:
    """Rough token estimation (4 chars ~= 1 token for English)."""
    return max(1, len(text) // 4)


def check_token_budget(
    input_text: str,
    max_input: int = DEFAULT_MAX_INPUT_TOKENS,
    max_output: int = DEFAULT_MAX_OUTPUT_TOKENS,
    reserved_output: int = 512,
) -> TokenBudget:
    """Check if input fits within token budget."""
    input_tokens = estimate_tokens(input_text)
    return TokenBudget(
        input_tokens=input_tokens,
        output_tokens=0,
        max_input=max_input,
        max_output=max_output,
        remaining_input=max_input - input_tokens,
        remaining_output=max_output - reserved_output,
    )


def enforce_token_budget(
    messages: list[BaseMessage],
    max_input: int = DEFAULT_MAX_INPUT_TOKENS,
    max_output: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> list[BaseMessage]:
    """Truncate message history to fit token budget (keeps most recent)."""
    total_tokens = sum(estimate_tokens(extract_message_text(m)) for m in messages)
    if total_tokens <= max_input:
        return messages

    # Keep system message if present, then most recent messages
    system_msgs = [m for m in messages if getattr(m, "type", "") == "system"]
    other_msgs = [m for m in messages if getattr(m, "type", "") != "system"]

    kept = list(system_msgs)
    budget = max_input - sum(estimate_tokens(extract_message_text(m)) for m in kept)

    for msg in reversed(other_msgs):
        msg_tokens = estimate_tokens(extract_message_text(msg))
        if msg_tokens <= budget:
            kept.insert(len(system_msgs), msg)
            budget -= msg_tokens
        else:
            break

    return kept


def extract_message_text(message: BaseMessage) -> str:
    """Extract text content from a LangChain message."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


# =============================================================================
# Structured Output Validation
# =============================================================================


def validate_structured_output(
    output: Any,
    schema: type[BaseModel],
    repair: bool = False,
) -> GuardrailResult:
    """Validate LLM output against a Pydantic schema."""
    violations = []
    sanitized = None
    repair_failed = False

    try:
        if isinstance(output, str):
            parsed = json.loads(output)
        elif isinstance(output, dict):
            parsed = output
        else:
            parsed = output.model_dump() if hasattr(output, "model_dump") else {}

        validated = schema.model_validate(parsed)
        sanitized = validated.model_dump_json()
        return GuardrailResult(passed=True, violations=[], sanitized_content=sanitized)

    except (ValidationError, json.JSONDecodeError) as e:
        violations.append(f"Schema validation failed: {e}")
        if repair and isinstance(output, str):
            # Attempt simple repair: extract JSON from markdown code blocks
            json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", output, re.DOTALL)
            if json_match:
                try:
                    repaired = json.loads(json_match.group(1))
                    validated = schema.model_validate(repaired)
                    sanitized = validated.model_dump_json()
                    return GuardrailResult(
                        passed=True,
                        violations=[],
                        sanitized_content=sanitized,
                        metadata={"repaired": True},
                    )
                except (json.JSONDecodeError, ValidationError):
                    # Repair attempt failed; record it and fall through to validation error.
                    repair_failed = True
        return GuardrailResult(
            passed=False,
            violations=violations,
            sanitized_content=None,
            metadata=(
                {"repaired": False, "repair_failed": True} if repair_failed else None
            ),
        )


# =============================================================================
# Input/Output Guardrails
# =============================================================================


def check_input(
    messages: list[BaseMessage], config: dict | None = None
) -> GuardrailResult:
    """Comprehensive input validation before LLM call."""
    config = config or {}
    violations = []
    all_text = "\n".join(extract_message_text(m) for m in messages)

    # Token budget
    budget = check_token_budget(
        all_text,
        config.get("max_input", DEFAULT_MAX_INPUT_TOKENS),
        config.get("max_output", DEFAULT_MAX_OUTPUT_TOKENS),
    )
    if budget.remaining_input < 0:
        violations.append(
            f"Input exceeds token budget: {budget.input_tokens} > {budget.max_input}"
        )

    # PII detection
    pii_violations = detect_pii(all_text)
    violations.extend(pii_violations)

    # Content length
    if len(all_text) > config.get("max_chars", 50000):
        violations.append(
            f"Input exceeds character limit: {len(all_text)} > {config['max_chars']}"
        )

    sanitized = sanitize_pii(all_text) if pii_violations else None
    return GuardrailResult(
        passed=len(violations) == 0,
        violations=violations,
        sanitized_content=sanitized,
        metadata={"token_budget": budget.__dict__} if not violations else None,
    )


def check_output(response: BaseMessage, config: dict | None = None) -> GuardrailResult:
    """Comprehensive output validation after LLM call."""
    config = config or {}
    violations = []
    text = extract_message_text(response)

    # Token budget
    output_tokens = estimate_tokens(text)
    max_output = config.get("max_output", DEFAULT_MAX_OUTPUT_TOKENS)
    if output_tokens > max_output:
        violations.append(
            f"Output exceeds token budget: {output_tokens} > {max_output}"
        )

    # PII detection
    pii_violations = detect_pii(text)
    violations.extend(pii_violations)

    # Empty response
    if not text.strip():
        violations.append("Empty response from LLM")

    sanitized = sanitize_pii(text) if pii_violations else None
    return GuardrailResult(
        passed=len(violations) == 0,
        violations=violations,
        sanitized_content=sanitized,
        metadata={"output_tokens": output_tokens},
    )


# =============================================================================
# Convenience: Full Guardrail Pipeline
# =============================================================================


def run_guardrails(
    messages: list[BaseMessage],
    response: BaseMessage | None = None,
    output_schema: type[BaseModel] | None = None,
    config: dict | None = None,
) -> dict[str, GuardrailResult]:
    """Run full guardrail pipeline: input -> (output) -> (schema)."""
    config = config or {}
    results = {}

    # Input check
    results["input"] = check_input(messages, config)

    # Output check (if response provided)
    if response is not None:
        results["output"] = check_output(response, config)

        # Schema validation (if schema provided)
        if output_schema is not None:
            results["schema"] = validate_structured_output(
                extract_message_text(response),
                output_schema,
                repair=config.get("repair_schema", False),
            )

    return results


# =============================================================================
# DCAF-Specific Guardrails
# =============================================================================


class DCAFPlanSchema(BaseModel):
    """Schema for validated TODO plans."""

    todos: list[dict[str, Any]] = Field(min_length=1, max_length=20)
    reasoning: str = Field(min_length=5)


class DCAFSynthesisSchema(BaseModel):
    """Schema for final synthesis output."""

    summary: str = Field(min_length=20)
    findings: list[str] = Field(min_length=1)
    artifacts: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


def validate_dcaf_plan(output: str) -> GuardrailResult:
    """Validate a DCAF plan output."""
    return validate_structured_output(output, DCAFPlanSchema, repair=True)


def validate_dcaf_synthesis(output: str) -> GuardrailResult:
    """Validate a DCAF synthesis output."""
    return validate_structured_output(output, DCAFSynthesisSchema, repair=True)
