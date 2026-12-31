import io
import json
import re
import sys
from pathlib import Path

import pytest
from botocore.exceptions import ClientError, ReadTimeoutError

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from service.pii import for_classifier, redact
from service.triage import UNSAFE, TriageService
from service.validation import Handover, InvalidOutput, UnsafeOutput, check_rules, parse

CFG = json.loads((ROOT / "config.json").read_text())["service"]
SAMPLES = json.loads((ROOT / "sample_data" / "complaints.json").read_text(encoding="utf-8"))
GUARDRAILS = {"input": {"id": "in", "version": "DRAFT"}, "output": {"id": "out", "version": "DRAFT"}}
GOOD = {"summary": "The customer paid the card balance early but was charged a $35 late fee.",
        "key_issue": "Late fee dispute", "urgency": "low", "handover_note": "Check the payment date on the account."}
THROTTLED = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Converse")
TIMEOUT = ReadTimeoutError(endpoint_url="https://example")


class FakeAws:
    """Stands in for SageMaker and Bedrock and records what each one was sent."""
    def __init__(self, replies=(GOOD,), label="credit_card", confidence=0.95, classifier_error=None,
                 guardrail_error=None, block_output=False):
        self.replies, self.label, self.confidence = list(replies), label, confidence
        self.classifier_error, self.guardrail_error, self.block_output = classifier_error, guardrail_error, block_output
        self.to_classifier, self.to_model = [], []

    def invoke_endpoint(self, Body, **_):
        if self.classifier_error:
            raise self.classifier_error
        self.to_classifier.append(Body)
        return {"Body": io.BytesIO(json.dumps({"label": self.label, "confidence": self.confidence}).encode())}

    def apply_guardrail(self, source, content, **_):
        if self.guardrail_error:
            raise self.guardrail_error
        text = content[0]["text"]["text"]
        if source == "INPUT":
            return {"action": "NONE", "outputs": []}  # misses every name, so the local rules must catch them
        return {"action": "GUARDRAIL_INTERVENED", "assessments": [{"contentPolicy": {}}]} if self.block_output else {"action": "NONE"}

    def converse(self, messages, **_):
        self.to_model.append(messages[0]["content"][0]["text"])
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return {"output": {"message": {"content": [{"text": reply if isinstance(reply, str) else json.dumps(reply)}]}}}


def run(aws, sample=0):
    return TriageService(CFG, GUARDRAILS, aws, aws).handle(SAMPLES[sample]["complaint"], SAMPLES[sample]["customer"])


# Normal flow
def test_complete_flow():
    r = run(FakeAws())
    assert (r.status, r.team, r.handover["urgency"]) == ("complete", "Card Services", "low")


# Sensitive data
@pytest.mark.parametrize("i", range(len(SAMPLES)))
def test_no_personal_data_reaches_either_model(i):
    aws = FakeAws()
    run(aws, i)
    sent = " ".join(aws.to_classifier + aws.to_model)
    case = SAMPLES[i]
    secrets = {w for w in case["customer"]["name"].split()} | {case["customer"]["address"]}
    secrets |= set(re.findall(r"[\w.+-]+@[\w.-]+\w|\+?\d[\d ]{7,}\d", case["complaint"]))
    for secret in secrets | {"Kavindi", "Sampleton", "Priya"}:
        assert secret not in sent


def test_redaction_keeps_amounts_and_dates():
    text = redact("Charged $1,250.00 on 12/05/2026 after 30 days, call 070-000-0000")
    assert "$1,250.00" in text and "12/05/2026" in text and "30 days" in text and "[PHONE]" in text


@pytest.mark.parametrize("text", ["I spoke with Kasun Perera today. Kasun was rude.", "Mr. Perera called me.",
                                  "My sister Priya helped.", "The manager Anne-Marie O'Neil refused."])
def test_other_peoples_names_are_masked(text):
    out = redact(text)
    assert "[NAME]" in out and not any(n in out for n in ("Kasun", "Perera", "Priya", "Anne", "Neil"))


def test_ordinary_text_is_not_masked():
    text = "On 3 March the Bank charged me. I called three times. I told the agent. The fee stayed. " \
           "I spoke to them and to my husband. She refused."
    assert redact(text) == text


def test_guardrail_masking_is_applied():
    class Masks(FakeAws):
        def apply_guardrail(self, source, content, **k):
            text = content[0]["text"]["text"]
            return {"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": text.replace("March", "{NAME}")}]} \
                if source == "INPUT" else {"action": "NONE"}
    aws = Masks()
    run(aws)
    assert "On 3 [NAME]" in aws.to_model[0]


def test_classifier_sees_the_mask_it_was_trained_on():
    assert for_classifier("Call [PHONE]") == "Call XXXX"


def test_model_is_not_called_if_pii_check_is_down():
    aws = FakeAws(guardrail_error=THROTTLED)
    r = run(aws)
    assert aws.to_model == [] and r.status == "manual_review" and r.team == "Card Services"


# Output validation
@pytest.mark.parametrize("bad", ["plain text", {**GOOD, "urgency": "urgent"}, {**GOOD, "extra": 1},
                                 {k: v for k, v in GOOD.items() if k != "summary"},
                                 {**GOOD, "summary": "The customer was charged a $99 late fee by the bank."}])
def test_invalid_output_is_rejected(bad):
    with pytest.raises(InvalidOutput):
        parse(bad if isinstance(bad, str) else json.dumps(bad), "a $35 late fee")


def test_one_retry_then_success():
    aws = FakeAws(replies=["not json", GOOD])
    assert run(aws).status == "complete" and len(aws.to_model) == 2


def test_two_invalid_replies_go_to_a_person():
    aws = FakeAws(replies=["not json"])
    r = run(aws)
    assert r.status == "manual_review" and r.handover is None and len(aws.to_model) == 2


# Output safety
@pytest.mark.parametrize("note", ["The bank will refund the customer today.", "A refund is guaranteed.",
                                  "Call the customer on 070-000-0000."])
def test_rules_block_promises_and_leaks(note):
    with pytest.raises(UnsafeOutput):
        check_rules(Handover(**{**GOOD, "handover_note": note}))


def test_reporting_a_refund_request_is_allowed():
    check_rules(Handover(**{**GOOD, "handover_note": "The customer asks for a refund. Check if one is due."}))


def test_guardrail_block_hides_the_text():
    r = run(FakeAws(replies=[UNSAFE], block_output=True))
    assert r.status == "manual_review" and r.handover is None and "idiot" not in str(r)


# Dependency failures
@pytest.mark.parametrize("error", [THROTTLED, TIMEOUT])
def test_model_outage_still_routes_the_complaint(error):
    r = run(FakeAws(replies=[error]))
    assert (r.status, r.team, r.handover) == ("manual_review", "Card Services", None)


def test_classifier_outage_goes_to_manual_triage_with_a_summary():
    r = run(FakeAws(classifier_error=TIMEOUT))
    assert r.team == "Manual Triage" and r.status == "manual_review" and r.handover


def test_low_confidence_goes_to_manual_triage():
    assert run(FakeAws(confidence=0.4)).team == "Manual Triage"


def test_short_complaint_skips_the_model():
    aws = FakeAws(label="bank_account")
    r = run(aws, 2)
    assert aws.to_model == [] and r.status == "complete"
