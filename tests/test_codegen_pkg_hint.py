"""Sandbox-mode package hint: opt-in full-stack advertisement (Tier-2b).

Default sandbox runs keep the minimal "numpy + stdlib, no sklearn" hint. When
``experiment.sandbox.available_packages`` is set (a full-stack interpreter such
as a project .venv), the hint advertises those packages and drops the sklearn
ban, removing the contradiction with ``network_disabled_guidance`` that
previously drove generated code to synthetic numpy fallbacks.
"""

from __future__ import annotations

from researchclaw.config import SandboxConfig, _parse_experiment_config
from researchclaw.pipeline.stage_impls._code_generation import (
    _offline_guidance,
    _sandbox_pkg_hint,
)
from researchclaw.prompts import PromptManager

PM = PromptManager()


def test_default_sandbox_hint_is_minimal_and_forbids_sklearn():
    hint = _sandbox_pkg_hint(SandboxConfig(), PM)
    assert "Do NOT use" in hint
    assert "sklearn" in hint  # named in the forbidden list
    assert "ONLY numpy and stdlib" in hint


def test_full_stack_hint_advertises_stack_and_does_not_forbid():
    cfg = SandboxConfig(
        available_packages=["numpy", "scipy", "sklearn", "pandas", "matplotlib"]
    )
    hint = _sandbox_pkg_hint(cfg, PM)
    for pkg in ("numpy", "scipy", "sklearn", "pandas", "matplotlib"):
        assert pkg in hint
    assert "Do NOT use" not in hint
    assert "sklearn.datasets" in hint  # nudges toward real bundled data


def test_full_stack_hint_dedupes_numpy():
    cfg = SandboxConfig(available_packages=["numpy", "numpy", "sklearn"])
    hint = _sandbox_pkg_hint(cfg, PM)
    assert hint.count("numpy") == 1  # user-listed numpy rendered once
    assert "sklearn" in hint
    assert "Do NOT use" not in hint


def test_blank_entries_fall_back_to_default():
    # Whitespace-only / empty entries are stripped; if nothing remains, the
    # minimal default hint is used (no empty "AVAILABLE PACKAGES: stdlib ,, .").
    hint = _sandbox_pkg_hint(SandboxConfig(available_packages=["", "   "]), PM)
    assert "ONLY numpy and stdlib" in hint
    assert "Do NOT use" in hint


def test_network_disabled_guidance_keeps_provenance_and_no_synthetic():
    block = PM.block("network_disabled_guidance", dataset_cache_root="/opt/datasets")
    assert "DATASET_USED" in block
    assert "synthetic" in block.lower()  # the "do not fall back to synthetic" line


def test_available_packages_parses_from_config():
    exp = _parse_experiment_config(
        {"mode": "sandbox", "sandbox": {"available_packages": ["scipy", "sklearn"]}}
    )
    assert exp.sandbox.available_packages == ["scipy", "sklearn"]


def test_available_packages_defaults_empty():
    exp = _parse_experiment_config({"mode": "sandbox", "sandbox": {}})
    assert exp.sandbox.available_packages == []


def test_available_packages_scalar_string_coerced_to_list():
    # YAML `available_packages: sklearn` must not be iterated char-by-char.
    exp = _parse_experiment_config(
        {"mode": "sandbox", "sandbox": {"available_packages": "sklearn"}}
    )
    assert exp.sandbox.available_packages == ["sklearn"]


def test_offline_guidance_default_is_docker_torchvision():
    guidance = _offline_guidance(SandboxConfig(), "sandbox", PM)
    assert "CIFAR" in guidance  # torchvision pre-cached set
    assert "one of the 6 pre-cached" in guidance  # the adapt-to-six steering
    assert "DATASET_USED" in guidance


def test_offline_guidance_full_stack_is_bundled_not_torchvision():
    guidance = _offline_guidance(
        SandboxConfig(available_packages=["sklearn"]), "sandbox", PM
    )
    assert "sklearn.datasets" in guidance  # appended because sklearn is listed
    # safety rules preserved
    assert "DATASET_USED" in guidance
    assert "NO NETWORK" in guidance
    assert "synthetic" in guidance.lower()  # no-synthetic-fallback rule
    # the Docker-only dataset steering is gone (resolves the contradiction)
    assert "CIFAR" not in guidance
    assert "one of the 6 pre-cached" not in guidance


def test_offline_guidance_non_sklearn_full_stack_omits_sklearn():
    # A full-stack list without sklearn must NOT be told to use sklearn.datasets.
    guidance = _offline_guidance(
        SandboxConfig(available_packages=["pandas", "scipy"]), "sandbox", PM
    )
    assert "sklearn" not in guidance
    # generic offline rules still present
    assert "DATASET_USED" in guidance
    assert "NO NETWORK" in guidance
    assert "synthetic" in guidance.lower()
    assert "AVAILABLE PACKAGES" in guidance
    assert "CIFAR" not in guidance


def test_offline_guidance_docker_mode_ignores_sandbox_available_packages():
    # sandbox.available_packages is a local-sandbox concept; docker mode must
    # keep the Docker/torchvision offline guidance even if it is set.
    cfg = SandboxConfig(available_packages=["sklearn"])
    docker_guidance = _offline_guidance(cfg, "docker", PM)
    sandbox_guidance = _offline_guidance(cfg, "sandbox", PM)
    # docker -> Docker/torchvision block (ignores sandbox.available_packages)
    assert "CIFAR" in docker_guidance
    assert "one of the 6 pre-cached" in docker_guidance
    assert "sklearn.datasets" not in docker_guidance
    # sandbox -> local full-stack block
    assert "sklearn.datasets" in sandbox_guidance
    assert "CIFAR" not in sandbox_guidance
