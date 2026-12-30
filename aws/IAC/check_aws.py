"""Check that this AWS account can run the project. Prints no account IDs or keys.

python aws/IAC/check_aws.py                    # check only
python aws/IAC/check_aws.py --request-quotas   # also request the missing SageMaker quotas
"""
import argparse
import re

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

NEEDED = ["ml.m5.large for training job usage", "ml.m5.large for processing job usage"]
SMALL_MODELS = ["nova-micro", "nova-lite", "nova-2-lite", "gpt-oss-20b", "ministral", "gemma", "haiku"]
ERRORS = (BotoCoreError, ClientError)


def clean(e) -> str:
    return re.sub(r"\d{12}", "<account>", str(e))[:260]


def candidates(bedrock) -> list[str]:
    ids = []
    for m in bedrock.list_foundation_models(byOutputModality="TEXT")["modelSummaries"]:
        if "ON_DEMAND" in m.get("inferenceTypesSupported", []):
            ids.append(m["modelId"])
    for page in bedrock.get_paginator("list_inference_profiles").paginate():
        ids += [p["inferenceProfileId"] for p in page["inferenceProfileSummaries"]]
    return [i for name in SMALL_MODELS for i in [x for x in ids if name in x][:2]]


def check_bedrock(region: str) -> None:
    print("\n1. Bedrock models")
    cfg = Config(region_name=region, retries={"max_attempts": 1}, read_timeout=30)
    try:
        ids = candidates(boto3.client("bedrock", config=cfg))
    except ERRORS as e:
        return print("   FAILED to list models:", clean(e))
    runtime, working = boto3.client("bedrock-runtime", config=cfg), []
    for model in ids:
        try:
            runtime.converse(modelId=model, inferenceConfig={"maxTokens": 100},
                             messages=[{"role": "user", "content": [{"text": "Say hello."}]}])
            working.append(model)
            print("   OK     ", model)
        except ERRORS as e:
            print("   FAILED ", model, "-", clean(e))
        if len(working) == 2:
            break
    print("   RESULT:", f"use {working[0]}" if working else "no model worked")


def check_sagemaker(region: str, request: bool) -> None:
    print("\n2. SageMaker quotas")
    sq = boto3.client("service-quotas", region_name=region)
    try:
        quotas = {q["QuotaName"]: q for page in sq.get_paginator("list_service_quotas")
                  .paginate(ServiceCode="sagemaker") for q in page["Quotas"]}
    except ERRORS as e:
        return print("   FAILED to read quotas:", clean(e))
    for name in NEEDED:
        q = quotas.get(name)
        if q is None:
            print("   MISSING", name)
            continue
        print("   OK     " if q["Value"] >= 1 else "   ZERO   ", name, q["Value"])
        if q["Value"] < 1 and request:
            try:
                r = sq.request_service_quota_increase(
                    ServiceCode="sagemaker", QuotaCode=q["QuotaCode"], DesiredValue=1)
                print("            requested:", r["RequestedQuota"]["Status"])
            except ERRORS as e:
                print("            request:", clean(e))
    for kind in ("training", "processing"):
        end = f" for {kind} job usage"
        ready = sorted(n[:-len(end)] for n, q in quotas.items()
                       if n.endswith(end) and "spot" not in n and q["Value"] >= 1)
        print(f"   Usable now for {kind}:", ", ".join(ready[:12]) or "none")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--region", default="ap-south-1")
    p.add_argument("--request-quotas", action="store_true")
    a = p.parse_args()
    try:
        arn = boto3.client("sts", region_name=a.region).get_caller_identity()["Arn"]
        print("Signed in as", arn.split(":")[-1])
    except ERRORS as e:
        raise SystemExit("Not signed in: " + clean(e))
    check_bedrock(a.region)
    check_sagemaker(a.region, a.request_quotas)
