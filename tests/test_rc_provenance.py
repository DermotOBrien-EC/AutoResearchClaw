"""Unit tests for the Stage-12 dataset-provenance gate building blocks.

Covers the pure helpers (stamp parser, contract check, report builder), the
``DataProvenancePolicy`` coercion, and the persisted-first policy resolver.
The integrated gate behaviour through ``_execute_experiment_run`` lives in
``tests/test_rc_executor.py::TestDatasetProvenanceGate``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from researchclaw.domains.detector import (
    DataProvenancePolicy,
    DomainProfile,
    VALID_PROVENANCE_POLICIES,
    _coerce_provenance_policy,
)
from researchclaw.pipeline._helpers import (
    _build_provenance_report,
    _check_dataset_provenance,
    _parse_dataset_used_stamp,
)
from researchclaw.pipeline.stage_impls._execution import _resolve_provenance_policy


# --------------------------------------------------------------------------
# Stamp parser
# --------------------------------------------------------------------------
def test_parse_stamp_none_when_absent():
    assert _parse_dataset_used_stamp("nothing here") is None
    assert _parse_dataset_used_stamp("") is None


def test_parse_stamp_basic():
    assert _parse_dataset_used_stamp("foo\nDATASET_USED: MNIST\nbar") == "MNIST"


def test_parse_stamp_case_insensitive_and_stripped():
    assert _parse_dataset_used_stamp("dataset_used:   CIFAR10  \n") == "CIFAR10"


def test_parse_stamp_last_match_wins():
    out = _parse_dataset_used_stamp("DATASET_USED: MNIST\nDATASET_USED: CIFAR10\n")
    assert out == "CIFAR10"


def test_parse_stamp_empty_value_is_none():
    assert _parse_dataset_used_stamp("DATASET_USED:   \n") is None


# --------------------------------------------------------------------------
# Contract check
# --------------------------------------------------------------------------
def test_check_contract_missing_stamp():
    ok, reason = _check_dataset_provenance(None)
    assert ok is False
    assert "no DATASET_USED" in reason


def test_check_contract_real_dataset():
    ok, _ = _check_dataset_provenance("MNIST")
    assert ok is True


@pytest.mark.parametrize(
    "name", ["synthetic_mnist", "random_blobs", "toy_set", "generated_data", "dummy"]
)
def test_check_contract_rejects_synthetic_markers(name):
    ok, _ = _check_dataset_provenance(name)
    assert ok is False


# --------------------------------------------------------------------------
# Report builder: contract result vs enforcement result
# --------------------------------------------------------------------------
def test_report_real_required_missing_is_hard_fail():
    r = _build_provenance_report(
        policy="real_dataset_required", stamp=None, contract_ok=False,
        reason="x", enforce_enabled=True, run_status="completed",
    )
    assert r["enforced"] is True and r["hard_fail"] is True


def test_report_real_required_present_passes():
    r = _build_provenance_report(
        policy="real_dataset_required", stamp="MNIST", contract_ok=True,
        reason="x", enforce_enabled=True, run_status="completed",
    )
    assert r["enforced"] is True and r["hard_fail"] is False


@pytest.mark.parametrize("policy", ["synthetic_allowed", "simulation_required", "unspecified"])
def test_report_non_enforcing_policies_never_hard_fail(policy):
    r = _build_provenance_report(
        policy=policy, stamp=None, contract_ok=False,
        reason="x", enforce_enabled=True, run_status="completed",
    )
    assert r["contract_ok"] is False
    assert r["enforced"] is False
    assert r["hard_fail"] is False


def test_report_kill_switch_disables_enforcement():
    r = _build_provenance_report(
        policy="real_dataset_required", stamp=None, contract_ok=False,
        reason="x", enforce_enabled=False, run_status="completed",
    )
    assert r["enforced"] is False and r["hard_fail"] is False


def test_report_failed_run_is_not_enforced():
    r = _build_provenance_report(
        policy="real_dataset_required", stamp=None, contract_ok=False,
        reason="x", enforce_enabled=True, run_status="failed",
    )
    assert r["enforced"] is False and r["hard_fail"] is False


# --------------------------------------------------------------------------
# Policy coercion + enum
# --------------------------------------------------------------------------
def test_coerce_valid_passthrough():
    assert _coerce_provenance_policy("real_dataset_required") == "real_dataset_required"


def test_coerce_invalid_and_missing_fail_open():
    assert _coerce_provenance_policy("bogus") == "unspecified"
    assert _coerce_provenance_policy(None) == "unspecified"
    assert _coerce_provenance_policy("") == "unspecified"


def test_valid_policy_set_matches_enum():
    assert VALID_PROVENANCE_POLICIES == {p.value for p in DataProvenancePolicy}
    assert len(VALID_PROVENANCE_POLICIES) == 4


# --------------------------------------------------------------------------
# Resolver: persisted Stage-9 artifact first, detection only as fallback
# --------------------------------------------------------------------------
def _cfg(topic: str = "test-driven science") -> SimpleNamespace:
    return SimpleNamespace(research=SimpleNamespace(topic=topic))


def _write_domain_profile(run_dir: Path, policy) -> None:
    s9 = run_dir / "stage-09"
    s9.mkdir(parents=True, exist_ok=True)
    payload: dict = {"domain_id": "x"}
    if policy is not None:
        payload["data_provenance_policy"] = policy
    (s9 / "domain_profile.json").write_text(json.dumps(payload), encoding="utf-8")


def test_resolver_prefers_persisted_policy(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_domain_profile(run_dir, "real_dataset_required")

    import researchclaw.domains.detector as det

    def _boom(*a, **k):
        raise AssertionError("detect_domain must not be called when policy is persisted")

    monkeypatch.setattr(det, "detect_domain", _boom)
    assert _resolve_provenance_policy(_cfg(), run_dir) == "real_dataset_required"


def test_resolver_falls_back_when_artifact_absent(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    import researchclaw.domains.detector as det
    monkeypatch.setattr(
        det, "detect_domain",
        lambda *a, **k: DomainProfile(
            domain_id="d", display_name="D", data_provenance_policy="synthetic_allowed"
        ),
    )
    assert _resolve_provenance_policy(_cfg(), run_dir) == "synthetic_allowed"


def test_resolver_falls_back_on_malformed_artifact(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    (run_dir / "stage-09").mkdir(parents=True)
    (run_dir / "stage-09" / "domain_profile.json").write_text("{not json", encoding="utf-8")
    import researchclaw.domains.detector as det
    monkeypatch.setattr(
        det, "detect_domain",
        lambda *a, **k: DomainProfile(
            domain_id="d", display_name="D", data_provenance_policy="unspecified"
        ),
    )
    assert _resolve_provenance_policy(_cfg(), run_dir) == "unspecified"


def _no_detect(monkeypatch, msg: str) -> None:
    import researchclaw.domains.detector as det

    def _boom(*a, **k):
        raise AssertionError(msg)

    monkeypatch.setattr(det, "detect_domain", _boom)


def test_resolver_unknown_persisted_value_is_unspecified(tmp_path, monkeypatch):
    # A present, parseable artifact with an invalid policy value must fail open
    # to "unspecified" WITHOUT re-detecting (migration / fail-open rule).
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_domain_profile(run_dir, "garbage_policy")
    _no_detect(monkeypatch, "present artifact must not trigger detection")
    assert _resolve_provenance_policy(_cfg(), run_dir) == "unspecified"


def test_resolver_present_artifact_missing_key_is_unspecified(tmp_path, monkeypatch):
    # An older Stage-9 artifact predating the policy field (no key at all) must
    # also fail open to "unspecified" without re-detecting.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_domain_profile(run_dir, None)  # writes {"domain_id": "x"} — no policy key
    _no_detect(monkeypatch, "old artifact must not trigger detection")
    assert _resolve_provenance_policy(_cfg(), run_dir) == "unspecified"
