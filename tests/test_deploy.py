import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "aws"))
import deploy


class FakeSageMaker:
    """Registry with versions 1 and 2 approved and version 3 still pending."""
    status = {1: "Approved", 2: "Approved", 3: "PendingManualApproval"}

    def list_model_packages(self, ModelApprovalStatus, **_):
        return {"ModelPackageSummaryList": [{"ModelPackageVersion": v, "ModelPackageArn": f"arn/{v}"}
                                            for v, s in self.status.items() if s == ModelApprovalStatus]}


def test_newest_approved_version_is_chosen_not_the_pending_one():
    assert deploy.choose(FakeSageMaker()) == (2, "arn/2")


def test_rollback_to_an_older_approved_version():
    assert deploy.choose(FakeSageMaker(), 1) == (1, "arn/1")


def test_unapproved_version_cannot_be_deployed():
    with pytest.raises(SystemExit, match="not approved"):
        deploy.choose(FakeSageMaker(), 3)


def test_verification_fails_if_endpoint_serves_another_version(monkeypatch):
    monkeypatch.setattr(deploy, "live_package", lambda sm: "arn/1")
    monkeypatch.setattr(deploy, "classify", lambda text: {"label": "mortgage", "confidence": 0.9})
    monkeypatch.setattr(deploy, "unsigned_status", lambda text: 403)
    checks = deploy.verify(None, "arn/2")
    assert checks[0][1] is False and checks[-1][1] is True
