"""Create the AWS resources the pipeline needs, then upload the data. Safe to run again.

python aws/IAC/setup_aws.py --input data/<CFPB export>.csv
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import ClientError

ROLE = "complaint-triage-sagemaker-role"
GROUP = "complaint-triage-classifier"
TEXT, LABEL = "Consumer complaint narrative", "Product"


def tolerate(codes, fn, **kwargs):
    """Call fn, ignoring 'already exists' style errors. Returns True if it was created."""
    try:
        fn(**kwargs)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] in codes or "already exists" in str(e).lower():
            return False
        raise


def make_role(iam, bucket: str) -> str:
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
    new = tolerate({"EntityAlreadyExists"}, iam.create_role, RoleName=ROLE,
                   AssumeRolePolicyDocument=json.dumps(trust))
    iam.attach_role_policy(RoleName=ROLE, PolicyArn="arn:aws:iam::aws:policy/AmazonSageMakerFullAccess")
    iam.put_role_policy(RoleName=ROLE, PolicyName="project-bucket", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": f"arn:aws:s3:::{bucket}"},
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
             "Resource": f"arn:aws:s3:::{bucket}/*"}]}))
    print("Role   ", ROLE, "created" if new else "already there")
    if new:
        time.sleep(10)  # IAM changes take a few seconds to spread
    return iam.get_role(RoleName=ROLE)["Role"]["Arn"]


def make_bucket(s3, bucket: str, region: str) -> None:
    extra = {} if region == "us-east-1" else {"CreateBucketConfiguration": {"LocationConstraint": region}}
    new = tolerate({"BucketAlreadyOwnedByYou"}, s3.create_bucket, Bucket=bucket, **extra)
    s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True,
        "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    print("Bucket ", bucket, "created" if new else "already there", "(private)")


def shrink(src: str, dst: Path, classes) -> None:
    """Keep only the rows and columns prepare.py uses, so the upload is small."""
    df = pd.read_csv(src, dtype=str, usecols=[TEXT, LABEL, "Complaint ID"])
    df = df[df[TEXT].notna() & df[LABEL].isin(classes)]
    df.to_csv(dst, index=False, compression="gzip")
    print(f"Data    {len(df)} rows, {dst.stat().st_size / 1e6:.0f} MB to upload")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--region", default="ap-south-1")
    a = p.parse_args()
    if not Path(a.input).exists():
        raise SystemExit(f"File not found: {a.input}")
    session = boto3.Session(region_name=a.region)
    account = session.client("sts").get_caller_identity()["Account"]
    bucket = "complaint-triage-" + hashlib.sha256(account.encode()).hexdigest()[:10]

    s3 = session.client("s3")
    make_bucket(s3, bucket, a.region)
    role = make_role(session.client("iam"), bucket)
    new = tolerate(set(), session.client("sagemaker").create_model_package_group,
                   ModelPackageGroupName=GROUP, ModelPackageGroupDescription="CFPB complaint classifier")
    print("Registry", GROUP, "created" if new else "already there")

    raw = Path("data/raw.csv.gz")
    raw.parent.mkdir(exist_ok=True)
    shrink(a.input, raw, json.loads(Path("config.json").read_text())["classes"])
    s3.upload_file(str(raw), bucket, "input/raw.csv.gz")
    Path("aws_outputs.json").write_text(json.dumps(
        {"region": a.region, "bucket": bucket, "role_arn": role, "model_package_group": GROUP}, indent=2))
    print("DONE    settings saved to aws_outputs.json")
