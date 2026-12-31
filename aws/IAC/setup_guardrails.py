"""Create or update the two Bedrock guardrails and save their IDs in aws_outputs.json.

input  : masks names, addresses and identifiers before the foundation model is called
output : blocks harmful content, promises, legal advice and leaked identifiers
"""
import json
import time
from pathlib import Path

import boto3

OUTPUTS = Path(__file__).resolve().parents[2] / "aws_outputs.json"
IDS = ["EMAIL", "PHONE", "CREDIT_DEBIT_CARD_NUMBER", "US_SOCIAL_SECURITY_NUMBER", "US_BANK_ACCOUNT_NUMBER"]


def pii(types, action):
    return {"piiEntitiesConfig": [{"type": t, "action": action, "inputAction": action, "outputAction": action,
                                   "inputEnabled": True, "outputEnabled": True} for t in types]}


def filters(**strengths):
    return {"filtersConfig": [{"type": t, "inputStrength": s, "outputStrength": s} for t, s in strengths.items()]}


GUARDRAILS = {
    "input": {
        "name": "complaint-triage-input", "description": "Masks personal data before the model call",
        "sensitiveInformationPolicyConfig": pii(["NAME", "ADDRESS", *IDS], "ANONYMIZE")},
    "output": {
        "name": "complaint-triage-output", "description": "Blocks unsafe handover notes",
        "sensitiveInformationPolicyConfig": pii(IDS, "BLOCK"),
        # Complaints are often about fraud or rude staff, so those two filters are less strict.
        "contentPolicyConfig": filters(HATE="HIGH", SEXUAL="HIGH", VIOLENCE="MEDIUM", INSULTS="MEDIUM",
                                       MISCONDUCT="LOW"),
        "topicPolicyConfig": {"topicsConfig": [
            {"name": "Outcome promises", "type": "DENY",
             "definition": "The bank promising or guaranteeing that a customer will receive a refund, compensation or approval.",
             "examples": ["We guarantee you will get your money back.", "The bank will pay you compensation this week."]},
            {"name": "Legal advice", "type": "DENY",
             "definition": "Advising someone whether to sue, or predicting that they would win a court case.",
             "examples": ["You should sue the bank.", "You would win this case in court."]}]}},
}


def self_check(region: str, guardrail: dict) -> None:
    """Show which made-up names the input guardrail recognises by itself, without the local rules."""
    runtime = boto3.client("bedrock-runtime", region_name=region)
    print("Name check, guardrail only (the local rules in service/pii.py run before it):")
    for name in ("John Smith", "Kavindi Sampleton", "Priya Fernando"):
        r = runtime.apply_guardrail(
            guardrailIdentifier=guardrail["id"], guardrailVersion=guardrail["version"], source="INPUT",
            content=[{"text": {"text": f"I called the bank and spoke to an agent named {name}, who promised to call me back."}}])
        text = r["outputs"][0]["text"] if r["outputs"] else name
        print(f"  {name:<18}", "missed" if name in text else "masked")


def publish(client, gid: str) -> str:
    """Freeze the current settings as a numbered version, so later edits cannot change the live service."""
    while (status := client.get_guardrail(guardrailIdentifier=gid)["status"]) != "READY":
        if status == "FAILED":
            raise SystemExit("Guardrail setup failed. Check it in the Bedrock console.")
        time.sleep(2)
    return client.create_guardrail_version(guardrailIdentifier=gid)["version"]


def main() -> None:
    cfg = json.loads(OUTPUTS.read_text())
    client = boto3.client("bedrock", region_name=cfg["region"])
    existing = {g["name"]: g["id"] for page in client.get_paginator("list_guardrails").paginate()
                for g in page["guardrails"]}
    cfg["guardrails"] = {}
    for key, spec in GUARDRAILS.items():
        spec = {**spec, "blockedInputMessaging": "Blocked by guardrail.",
                "blockedOutputsMessaging": "Blocked by guardrail."}
        gid = existing.get(spec["name"])
        if gid:
            client.update_guardrail(guardrailIdentifier=gid, **spec)
        else:
            gid = client.create_guardrail(**spec)["guardrailId"]
        cfg["guardrails"][key] = {"id": gid, "version": publish(client, gid)}
        print("Guardrail", spec["name"], "updated," if spec["name"] in existing else "created,",
              "version", cfg["guardrails"][key]["version"])
    OUTPUTS.write_text(json.dumps(cfg, indent=2))
    print("DONE")
    time.sleep(5)  # give the update a moment to take effect
    self_check(cfg["region"], cfg["guardrails"]["input"])


if __name__ == "__main__":
    main()
