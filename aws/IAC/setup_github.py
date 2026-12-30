"""Let GitHub Actions on the main branch of one repository deploy, without stored AWS keys.

python aws/IAC/setup_github.py --repo ssharmil111/complaint-triage
"""
import argparse
import json
import urllib.request

import boto3
from botocore.exceptions import ClientError

HOST = "token.actions.githubusercontent.com"
ROLE = "complaint-triage-github-deploy"


def trust(account: str, repo: str, owner_id: int) -> dict:
    owner, name = repo.split("/")
    # Repositories created after 15 July 2026 include numeric IDs in the subject.
    subjects = [f"repo:{owner}@{owner_id}/{name}@*:ref:refs/heads/main", f"repo:{repo}:ref:refs/heads/main"]
    return {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Action": "sts:AssumeRoleWithWebIdentity",
        "Principal": {"Federated": f"arn:aws:iam::{account}:oidc-provider/{HOST}"},
        "Condition": {"StringEquals": {f"{HOST}:aud": "sts.amazonaws.com"},
                      "StringLike": {f"{HOST}:sub": subjects}}}]}


def permissions(account: str, region: str) -> dict:
    sm = f"arn:aws:sagemaker:{region}:{account}"
    return {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Resource": "*",
         "Action": ["sagemaker:ListModelPackages", "sagemaker:DescribeModelPackage"]},
        {"Effect": "Allow",
         "Action": ["sagemaker:CreateModel", "sagemaker:DescribeModel", "sagemaker:CreateEndpointConfig",
                    "sagemaker:DescribeEndpointConfig", "sagemaker:CreateEndpoint", "sagemaker:UpdateEndpoint",
                    "sagemaker:DescribeEndpoint", "sagemaker:DeleteEndpoint", "sagemaker:InvokeEndpoint"],
         "Resource": [f"{sm}:{kind}/complaint-triage*" for kind in ("model", "endpoint-config", "endpoint")]},
        {"Effect": "Allow", "Action": "iam:PassRole",
         "Resource": f"arn:aws:iam::{account}:role/complaint-triage-sagemaker-role",
         "Condition": {"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}}}]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, help="owner/name")
    p.add_argument("--region", default="ap-south-1")
    a = p.parse_args()
    with urllib.request.urlopen(f"https://api.github.com/users/{a.repo.split('/')[0]}", timeout=30) as r:
        owner_id = json.load(r)["id"]
    session = boto3.Session(region_name=a.region)
    iam, account = session.client("iam"), session.client("sts").get_caller_identity()["Account"]
    try:
        iam.create_open_id_connect_provider(Url=f"https://{HOST}", ClientIDList=["sts.amazonaws.com"])
    except ClientError as e:
        if e.response["Error"]["Code"] != "EntityAlreadyExists":
            raise
    policy = json.dumps(trust(account, a.repo, owner_id))
    try:
        iam.create_role(RoleName=ROLE, AssumeRolePolicyDocument=policy)
    except ClientError as e:
        if e.response["Error"]["Code"] != "EntityAlreadyExists":
            raise
        iam.update_assume_role_policy(RoleName=ROLE, PolicyDocument=policy)
    iam.put_role_policy(RoleName=ROLE, PolicyName="deploy", PolicyDocument=json.dumps(permissions(account, a.region)))
    print("DONE. In GitHub, add this repository variable:")
    print("  Name : AWS_DEPLOY_ROLE_ARN")
    print("  Value:", iam.get_role(RoleName=ROLE)["Role"]["Arn"])


if __name__ == "__main__":
    main()
