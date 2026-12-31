"""Checks on the foundation model's output before anyone sees it."""
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .pii import contains_pii


class InvalidOutput(Exception):
    """Wrong format or unsupported facts. Worth one retry."""


class UnsafeOutput(Exception):
    """Content that must not reach the agent. Never retried or shown."""


class Handover(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    summary: str = Field(min_length=20, max_length=900)
    key_issue: str = Field(min_length=5, max_length=200)
    urgency: Literal["low", "medium", "high"]
    handover_note: str = Field(min_length=10, max_length=600)

    def text(self) -> str:
        return "\n".join([self.summary, self.key_issue, self.handover_note])


def numbers(text: str) -> set:
    return {n.replace(",", "").rstrip(".").removesuffix(".00") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def parse(raw: str, source: str) -> Handover:
    """Validate the JSON structure, then check that every number appears in the complaint."""
    body = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw)
    try:
        result = Handover.model_validate(json.loads(body))
    except json.JSONDecodeError:
        raise InvalidOutput("not valid JSON") from None
    except ValidationError as e:
        fields = ", ".join(sorted({".".join(map(str, x["loc"])) or "object" for x in e.errors()}))
        raise InvalidOutput(f"schema check failed: {fields}") from None
    invented = numbers(result.text()) - numbers(source)
    if invented:
        raise InvalidOutput(f"numbers not in the complaint: {', '.join(sorted(invented))}")
    return result


PROMISES = re.compile(
    r"\b(?:we|the bank|the company|you)\s+(?:will|shall|guarantee|promise)\b[^.]{0,80}"
    r"\b(?:refund|compensat\w*|reimburse\w*|waive\w*|approve\w*|credit(?:ed)?)\b|\bguaranteed\b", re.I)


def check_rules(result: Handover) -> None:
    """Deterministic safety rules. The Bedrock guardrail runs after these."""
    if contains_pii(result.text()):
        raise UnsafeOutput("personal data in output")
    if PROMISES.search(result.text()):
        raise UnsafeOutput("promise made on the bank's behalf")
