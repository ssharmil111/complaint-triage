"""Create or update the SageMaker pipeline, run it and follow its progress.

python aws/pipeline.py                    # normal run: ends with a model waiting for approval
python aws/pipeline.py --shuffle-labels   # failure test: the gate must reject the model

Steps: Prepare -> Train -> Evaluate -> Gate -> Register (pass) or RejectModel (fail)
"""
import argparse
import json
import re
import time
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
NAME = "complaint-triage-pipeline"
IMAGE = "720646828776.dkr.ecr.ap-south-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"
BASE = "/opt/ml/processing"
PREFERRED = ["ml.m5.large", "ml.t3.large", "ml.m5.xlarge", "ml.t3.xlarge", "ml.c5.xlarge", "ml.t3.medium"]


def processing(name, script, args, inputs, outputs, cfg, depends=(), files=()):
    """One pipeline step that runs a script from src/ in the scikit-learn container."""
    run = f"s3://{cfg['bucket']}/runs"
    s3_in = {"S3DataType": "S3Prefix", "S3InputMode": "File", "S3DataDistributionType": "FullyReplicated"}
    s3_out = lambda n: {"Std:Join": {"On": "/", "Values": [run, {"Get": "Execution.PipelineExecutionId"}, n]}}
    sources = {"code": f"s3://{cfg['bucket']}/code/", **{
        i: {"Get": "Parameters.InputData"} if i == "raw" else s3_out(i) for i in inputs}}
    step = {
        "Name": name, "Type": "Processing",
        "Arguments": {
            "RoleArn": cfg["role_arn"],
            "ProcessingResources": {"ClusterConfig": {
                "InstanceType": {"Get": "Parameters.InstanceType"}, "InstanceCount": 1, "VolumeSizeInGB": 30}},
            "StoppingCondition": {"MaxRuntimeInSeconds": 1800},
            "AppSpecification": {"ImageUri": IMAGE, "ContainerArguments": args,
                                 "ContainerEntrypoint": ["python3", f"{BASE}/code/{script}"]},
            "ProcessingInputs": [{"InputName": i, "AppManaged": False, "S3Input": {
                "S3Uri": uri, "LocalPath": f"{BASE}/{i}", **s3_in}} for i, uri in sources.items()],
            "ProcessingOutputConfig": {"Outputs": [{"OutputName": o, "AppManaged": False, "S3Output": {
                "S3Uri": s3_out(o), "LocalPath": f"{BASE}/{o}", "S3UploadMode": "EndOfJob"}} for o in outputs]},
        }}
    if depends:
        step["DependsOn"] = list(depends)
    if files:
        step["PropertyFiles"] = list(files)
    return step


def definition(cfg: dict, limits: dict) -> dict:
    config = f"{BASE}/code/config.json"
    out = lambda *p: {"Std:Join": {"On": "/", "Values": [
        f"s3://{cfg['bucket']}/runs", {"Get": "Execution.PipelineExecutionId"}, *p]}}
    metric = lambda name, param: {
        "Type": "GreaterThanOrEqualTo",
        "LeftValue": {"Std:JsonGet": {"PropertyFile": {"Get": "Steps.Evaluate.PropertyFiles.Report"}, "Path": name}},
        "RightValue": {"Get": f"Parameters.{param}"}}
    register = {
        "Name": "Register", "Type": "RegisterModel",
        "Arguments": {
            "ModelPackageGroupName": cfg["model_package_group"],
            "ModelApprovalStatus": "PendingManualApproval",
            "ModelMetrics": {"ModelQuality": {"Statistics": {
                "ContentType": "application/json", "S3Uri": out("report", "evaluation.json")}}},
            "InferenceSpecification": {
                "Containers": [{"Image": IMAGE, "ModelDataUrl": out("model", "model.tar.gz"), "Environment": {
                    "SAGEMAKER_PROGRAM": "inference.py",
                    "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                    "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
                    "SAGEMAKER_REGION": cfg["region"]}}],
                "SupportedContentTypes": ["application/json"],
                "SupportedResponseMIMETypes": ["application/json"]}}}
    reject = {"Name": "RejectModel", "Type": "Fail", "Arguments": {"ErrorMessage": {"Std:Join": {
        "On": " ", "Values": ["Gate rejected the model. Need macro F1 >=", {"Get": "Parameters.MinMacroF1"},
                              "and every class recall >=", {"Get": "Parameters.MinClassRecall"}]}}}}
    return {
        "Version": "2020-12-01",
        "Metadata": {},
        "Parameters": [
            {"Name": "InputData", "Type": "String", "DefaultValue": f"s3://{cfg['bucket']}/input/raw.csv.gz"},
            {"Name": "InstanceType", "Type": "String", "DefaultValue": "ml.t3.large"},
            {"Name": "ShuffleLabels", "Type": "String", "DefaultValue": "false"},
            {"Name": "MinMacroF1", "Type": "Float", "DefaultValue": limits["min_macro_f1"]},
            {"Name": "MinClassRecall", "Type": "Float", "DefaultValue": limits["min_class_recall"]}],
        "Steps": [
            processing("Prepare", "prepare.py",
                       ["--input", f"{BASE}/raw/raw.csv.gz", "--out", f"{BASE}/data", "--config", config],
                       ["raw"], ["data"], cfg),
            processing("Train", "train.py",
                       ["--train", f"{BASE}/data/train.csv", "--model", f"{BASE}/model/model.joblib",
                        "--package", "--shuffle-labels", {"Get": "Parameters.ShuffleLabels"}],
                       ["data"], ["model"], cfg, ["Prepare"]),
            processing("Evaluate", "evaluate.py",
                       ["--model", f"{BASE}/model/model.joblib", "--test", f"{BASE}/data/test.csv",
                        "--report", f"{BASE}/report/evaluation.json", "--config", config, "--report-only"],
                       ["data", "model"], ["report"], cfg, ["Train"],
                       [{"PropertyFileName": "Report", "OutputName": "report", "FilePath": "evaluation.json"}]),
            {"Name": "Gate", "Type": "Condition", "DependsOn": ["Evaluate"], "Arguments": {
                "Conditions": [metric("macro_f1", "MinMacroF1"), metric("min_class_recall", "MinClassRecall")],
                "IfSteps": [register], "ElseSteps": [reject]}}]}


def pick_instance(session) -> str:
    """First preferred instance type this account may use for processing jobs."""
    pages = session.client("service-quotas").get_paginator("list_service_quotas").paginate(ServiceCode="sagemaker")
    limits = {q["QuotaName"]: q["Value"] for page in pages for q in page["Quotas"]}
    for i in PREFERRED:
        if limits.get(f"{i} for processing job usage", 0) >= 1:
            return i
    raise SystemExit("No suitable processing instance has quota. Run aws/IAC/check_aws.py --request-quotas")


def hide(text) -> str:
    return re.sub(r"\d{12}", "<account>", str(text))


def follow(sm, arn: str) -> str:
    seen = {}
    while True:
        steps = sm.list_pipeline_execution_steps(PipelineExecutionArn=arn, SortOrder="Ascending")["PipelineExecutionSteps"]
        for s in steps:
            if seen.get(s["StepName"]) != s["StepStatus"]:
                seen[s["StepName"]] = s["StepStatus"]
                extra = s.get("Metadata", {}).get("Condition", {}).get("Outcome", "") or s.get("FailureReason", "")
                print(time.strftime("%H:%M:%S"), f"{s['StepName']:<12}", s["StepStatus"], hide(extra), flush=True)
        status = sm.describe_pipeline_execution(PipelineExecutionArn=arn)
        if status["PipelineExecutionStatus"] in ("Succeeded", "Failed", "Stopped"):
            if status.get("FailureReason"):
                print(hide(status["FailureReason"]))
            return status["PipelineExecutionStatus"]
        time.sleep(15)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shuffle-labels", action="store_true")
    p.add_argument("--instance", help="override the processing instance type")
    a = p.parse_args()
    cfg = json.loads((ROOT / "aws_outputs.json").read_text())
    if cfg["region"] != "ap-south-1":
        raise SystemExit("IMAGE is for ap-south-1; update it for " + cfg["region"])
    session = boto3.Session(region_name=cfg["region"])
    sm, s3 = session.client("sagemaker"), session.client("s3")
    instance = a.instance or pick_instance(session)

    for f in [*sorted((ROOT / "src").glob("*.py")), ROOT / "config.json"]:
        s3.upload_file(str(f), cfg["bucket"], f"code/{f.name}")
    limits = json.loads((ROOT / "config.json").read_text())["gate"]
    body = {"PipelineDefinition": json.dumps(definition(cfg, limits)), "RoleArn": cfg["role_arn"]}
    try:
        sm.describe_pipeline(PipelineName=NAME)
        sm.update_pipeline(PipelineName=NAME, **body)
    except sm.exceptions.ResourceNotFound:
        sm.create_pipeline(PipelineName=NAME, **body)

    arn = sm.start_pipeline_execution(PipelineName=NAME, PipelineParameters=[
        {"Name": "InstanceType", "Value": instance},
        {"Name": "ShuffleLabels", "Value": str(a.shuffle_labels).lower()}])["PipelineExecutionArn"]
    print("Started", NAME, arn.split("/")[-1], "on", instance)
    result = follow(sm, arn)
    print("RESULT:", result)
    raise SystemExit(result != "Succeeded")


if __name__ == "__main__":
    main()
