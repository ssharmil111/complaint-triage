"""Call the deployed classifier.

python aws/invoke.py "complaint text"             # signed with your AWS credentials
python aws/invoke.py "complaint text" --unsigned  # no credentials: AWS must refuse it
"""
import argparse
import json
import urllib.error
import urllib.request

import boto3
from botocore.config import Config

REGION = "ap-south-1"
ENDPOINT = "complaint-triage"


def classify(text: str) -> dict:
    client = boto3.client("sagemaker-runtime", config=Config(
        region_name=REGION, read_timeout=70, retries={"max_attempts": 3, "mode": "standard"}))
    r = client.invoke_endpoint(EndpointName=ENDPOINT, ContentType="application/json",
                               Body=json.dumps({"text": text}))
    return json.loads(r["Body"].read())


def unsigned_status(text: str) -> int:
    """Send the same request without a signature and return the HTTP status."""
    req = urllib.request.Request(
        f"https://runtime.sagemaker.{REGION}.amazonaws.com/endpoints/{ENDPOINT}/invocations",
        data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("--unsigned", action="store_true")
    a = p.parse_args()
    if a.unsigned:
        code = unsigned_status(a.text)
        print("HTTP", code, "- refused, as expected" if code == 403 else "- UNEXPECTED")
    else:
        print(json.dumps(classify(a.text), indent=2))
