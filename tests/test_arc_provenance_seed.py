"""ARC-Bench Stage-9 seeding carries the dataset-provenance policy.

``prepare_run.write_exp_plan`` seeds ``stage-09/domain_profile.json`` for the
benchmark slice. Bundled-profile domains use the profile's policy; ARC-Bench
domains with no bundled profile (e.g. ``ml_general``) derive it from the
manifest's declared datasets, so real-dataset ML topics still exercise the
Stage-12 gate's enforcement rather than always falling open.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_SCRIPTS = (
    Path(__file__).resolve().parents[1]
    / "experiments" / "arc_bench" / "scripts"
)


@pytest.fixture()
def prepare_run():
    sys.path.insert(0, str(_SCRIPTS))
    import prepare_run as pr  # noqa: E402

    return pr


def _manifest(topic_id: str, datasets=None) -> dict:
    return {
        "id": topic_id,
        "experiment_design": {
            "research_question": "q",
            "conditions": [],
            "metrics": [],
            "datasets": datasets or [],
        },
        "hypotheses": [],
    }


def _seed(prepare_run, tmp_path, manifest) -> dict:
    run_dir = tmp_path / manifest["id"]
    prepare_run.write_exp_plan(run_dir, manifest)
    return json.loads((run_dir / "stage-09" / "domain_profile.json").read_text())


def test_arc_seed_bundled_profile_wins(tmp_path, prepare_run):
    # P01 -> physics -> hep_ph (bundled) -> simulation_required (datasets ignored).
    dp = _seed(prepare_run, tmp_path, _manifest("P01"))
    assert dp["domain_id"] == "hep_ph"
    assert dp["data_provenance_policy"] == "simulation_required"


def test_arc_seed_ml01_real_datasets_require_real(tmp_path, prepare_run):
    # ML01 -> ml_general (no bundled profile); its manifest declares
    # sklearn.datasets.load_* sources, so enforcement is required.
    manifest = prepare_run.load_manifest("ML01")
    dp = _seed(prepare_run, tmp_path, manifest)
    assert dp["domain_id"] == "ml_general"
    assert dp["data_provenance_policy"] == "real_dataset_required"


def test_arc_seed_ml16_synthetic_datasets_allow_synthetic(tmp_path, prepare_run):
    # ML16 -> ml_general; its manifest declares synthetic bandit arms.
    manifest = prepare_run.load_manifest("ML16")
    dp = _seed(prepare_run, tmp_path, manifest)
    assert dp["domain_id"] == "ml_general"
    assert dp["data_provenance_policy"] == "synthetic_allowed"


def test_arc_seed_no_datasets_falls_open_to_unspecified(tmp_path, prepare_run):
    dp = _seed(prepare_run, tmp_path, _manifest("ML01", datasets=[]))
    assert dp["domain_id"] == "ml_general"
    assert dp["data_provenance_policy"] == "unspecified"


@pytest.mark.parametrize(
    "datasets,expected",
    [
        ([], "unspecified"),
        ([{"name": "wine", "source": "sklearn.datasets.load_wine"}], "real_dataset_required"),
        ([{"name": "iris", "source": "fetched via sklearn.datasets.fetch_openml"}], "real_dataset_required"),
        ([{"name": "x", "source": "synthetic numpy Rastrigin function"}], "synthetic_allowed"),
        ([{"name": "blobs", "source": "sklearn.datasets.make_blobs n=500"}], "synthetic_allowed"),
        ([{"name": "arms", "source": "10 Bernoulli bandit arms"}], "synthetic_allowed"),
        ([{"name": "env", "source": "CartPole environment rollouts"}], "synthetic_allowed"),
        ([{"name": "y", "source": "some opaque description"}], "unspecified"),
        # mixed real + synthetic -> synthetic_allowed (synthetic wins).
        (
            [
                {"name": "wine", "source": "sklearn.datasets.load_wine"},
                {"name": "toy", "source": "synthetic generator"},
            ],
            "synthetic_allowed",
        ),
    ],
)
def test_policy_from_datasets(prepare_run, datasets, expected):
    assert prepare_run._policy_from_datasets(datasets) == expected
