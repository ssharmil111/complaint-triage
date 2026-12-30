"""Deploy an APPROVED model version to the serverless endpoint, then verify it.

python aws/deploy.py               # newest approved version
python aws/deploy.py --version 1   # a specific approved version (rollback)
"""
import argparse
import json
import os
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from invoke import ENDPOINT, REGION, classify, unsigned_status

ROOT = Path(__file__).resolve().parents[1]
GROUP = "complaint-triage-classifier"
ROLE = "complaint-triage-sagemaker-role"
SERVERLESS = {"MemorySizeInMB": 2048, "MaxConcurrency": 2}


def choose(sm, version=None) -> tuple:
    """Return (version, arn). Only approved versions can ever be selected."""
    approved = {m["ModelPackageVersion"]: m["ModelPackageArn"] for m in sm.list_model_packages(
        ModelPackageGroupName=GROUP, ModelApprovalStatus="Approved", MaxResults=100)["ModelPackageSummaryList"]}
    if not approved:
        raise SystemExit("No approved model version. Approve one with aws/approve.py first.")
    version = version or max(approved)
    if version not in approved:
        raise SystemExit(f"Version {version} is not approved. Approved versions: {sorted(approved)}")
    return version, approved[version]


def endpoint_status(sm):
    try:
        return sm.describe_endpoint(EndpointName=ENDPOINT)["EndpointStatus"]
    except ClientError as e:
        if "Could not find" in str(e):
            return None
        raise


def release(sm, version: int, package_arn: str, role_arn: str) -> str:
    name = f"{ENDPOINT}-v{version}-{int(time.time())}"
    sm.create_model(ModelName=name, ExecutionRoleArn=role_arn,
                    PrimaryContainer={"ModelPackageName": package_arn})
    sm.create_endpoint_config(EndpointConfigName=name, ProductionVariants=[
        {"VariantName": "live", "ModelName": name, "ServerlessConfig": SERVERLESS}])
    status = endpoint_status(sm)
    if status == "Failed":  # a failed endpoint cannot be updated
        sm.delete_endpoint(EndpointName=ENDPOINT)
        sm.get_waiter("endpoint_deleted").wait(EndpointName=ENDPOINT)
        status = None
    action = sm.update_endpoint if status else sm.create_endpoint
    action(EndpointName=ENDPOINT, EndpointConfigName=name)
    print("Updating" if status else "Creating", "endpoint", ENDPOINT, "with version", version, flush=True)
    sm.get_waiter("endpoint_in_service").wait(EndpointName=ENDPOINT, WaiterConfig={"Delay": 15, "MaxAttempts": 80})
    return name


def live_package(sm) -> str:
    """Follow endpoint -> config -> model -> registry to see what is really being served."""
    config = sm.describe_endpoint(EndpointName=ENDPOINT)["EndpointConfigName"]
    model = sm.describe_endpoint_config(EndpointConfigName=config)["ProductionVariants"][0]["ModelName"]
    return sm.describe_model(ModelName=model)["PrimaryContainer"]["ModelPackageName"]


def verify(sm, package_arn: str) -> list:
    checks = [("Endpoint serves the approved version", live_package(sm) == package_arn, "")]
    samples = json.loads((ROOT / "sample_data" / "smoke_tests.json").read_text())
    for s in samples:
        got = classify(s["text"])
        checks.append((f"Signed request: {s['expected']}", got["label"] == s["expected"],
                       f"{got['label']} ({got['confidence']:.2f})"))
    code = unsigned_status(samples[0]["text"])
    checks.append(("Unsigned request is refused", code == 403, f"HTTP {code}"))
    return checks


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--version", type=lambda v: int(v) if v else None, default=None)
    a = p.parse_args()
    session = boto3.Session(region_name=REGION)
    sm = session.client("sagemaker")
    account = session.client("sts").get_caller_identity()["Account"]
    version, package = choose(sm, a.version)
    release(sm, version, package, f"arn:aws:iam::{account}:role/{ROLE}")
    checks = verify(sm, package)

    lines = [f"## Model version {version} on endpoint `{ENDPOINT}`", "", "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |" for name, ok, detail in checks]
    print("\n".join(lines))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    raise SystemExit(not all(ok for _, ok, _ in checks))


if __name__ == "__main__":
    main()
