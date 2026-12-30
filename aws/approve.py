"""Review registered model versions and approve or reject one.

python aws/approve.py                                       # list versions
python aws/approve.py --version 1 --approve --note "Passed gate, reviewed metrics"
python aws/approve.py --version 1 --reject  --note "Reason"
"""
import argparse
import json
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]


def metrics(s3, package: dict) -> dict:
    uri = package["ModelMetrics"]["ModelQuality"]["Statistics"]["S3Uri"]
    bucket, key = uri[5:].split("/", 1)
    return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--version", type=int)
    p.add_argument("--note", default="")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--approve", action="store_true")
    choice.add_argument("--reject", action="store_true")
    a = p.parse_args()
    if (a.approve or a.reject) and not (a.version and a.note):
        p.error("--approve and --reject need --version and --note")

    cfg = json.loads((ROOT / "aws_outputs.json").read_text())
    session = boto3.Session(region_name=cfg["region"])
    sm, s3 = session.client("sagemaker"), session.client("s3")
    found = {m["ModelPackageVersion"]: m["ModelPackageArn"] for m in sm.list_model_packages(
        ModelPackageGroupName=cfg["model_package_group"], MaxResults=100)["ModelPackageSummaryList"]}
    if a.approve or a.reject:
        if a.version not in found:
            raise SystemExit(f"Version {a.version} does not exist. Available: {sorted(found)}")
        sm.update_model_package(ModelPackageArn=found[a.version], ApprovalDescription=a.note,
                                ModelApprovalStatus="Approved" if a.approve else "Rejected")
    print(f"{'Version':<9}{'Status':<24}{'Macro F1':<10}{'Min recall':<12}Note")
    for v, arn in sorted(found.items()):
        d = sm.describe_model_package(ModelPackageName=arn)
        m = metrics(s3, d)
        print(f"{v:<9}{d['ModelApprovalStatus']:<24}{m['macro_f1']:<10.3f}{m['min_class_recall']:<12.3f}"
              f"{d.get('ApprovalDescription', '')}")


if __name__ == "__main__":
    main()
