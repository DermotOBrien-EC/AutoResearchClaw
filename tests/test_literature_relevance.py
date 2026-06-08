"""Stage-5 relevance ranking: topic-relevant candidates must be screened first.

Regression for the empty-shortlist failure where Stage 4 returns globally
famous but off-topic papers (citation-sorted), the char-budget truncation keeps
those and drops the relevant lower-cited papers, and the LLM screen then rejects
everything. The fix ranks candidates by a phrase/specificity-weighted relevance
score before truncation; citation/year are tie-breakers only.
"""

from __future__ import annotations

import json

from researchclaw.pipeline.stage_impls._literature import (
    _BROAD_TERMS,
    _extract_topic_phrases,
    _relevance_score,
    _select_screen_candidates,
)

KEYWORDS = [
    "calibration", "probability", "platt", "scaling", "isotonic", "regression",
    "brier", "random", "forest", "gradient", "boosted", "trees",
    "classification", "cross", "validation", "deep", "learning",
]
PHRASES = [
    "probability calibration", "platt scaling", "isotonic regression",
    "random forest", "brier score", "calibration error", "gradient boosting",
]

REL = {  # relevant, but LOW citation
    "title": "Probability calibration of random forests via isotonic regression",
    "abstract": "We evaluate probability calibration with Platt scaling and isotonic "
                "regression and report Brier score and expected calibration error.",
    "citation_count": 40, "year": 2022, "source": "openalex",
}
RADIO = {  # off-topic, HIGH citation, only the broad word 'calibration'
    "title": "IntCal20 Northern Hemisphere Radiocarbon Age Calibration Curve",
    "abstract": "A radiocarbon calibration curve spanning 55,000 years.",
    "citation_count": 5000, "year": 2020, "source": "openalex",
}
MEDCLS = {  # off-topic, HIGH citation, only broad words (classification/deep/learning/model)
    "title": "Deep learning for medical image classification",
    "abstract": "A deep learning model for classification of medical images.",
    "citation_count": 8000, "year": 2019, "source": "openalex",
}
PLANCK = {  # off-topic, HIGHEST citation, no topic overlap at all
    "title": "Planck 2018 results: cosmological parameters",
    "abstract": "Cosmological parameters estimated from the Planck satellite.",
    "citation_count": 10000, "year": 2020, "source": "openalex",
}
SEM_BROAD = {  # injected seminal, only the broad word 'calibration'
    "title": "A treatise on calibration", "abstract": "Foundational paper on calibration.",
    "year": 2015, "source": "seminal_library", "cite_key": "broad",
}
SEM_PHRASE = {  # injected seminal that genuinely matches a topic phrase
    "title": "Predicting good probabilities",
    "abstract": "Foundational paper on probability calibration.",
    "year": 2005, "source": "seminal_library", "cite_key": "phrase",
}


def _select(rows, max_chars=100_000):
    text = "\n".join(json.dumps(r) for r in rows)
    selected, dropped = _select_screen_candidates(
        text, KEYWORDS, PHRASES, max_chars=max_chars, max_abstract_len=500
    )
    return selected, dropped, [r["title"] for r in selected]


def test_relevant_outranks_high_citation_offtopic():
    _sel, _dropped, titles = _select([RADIO, MEDCLS, PLANCK, REL])
    # Pure off-topic papers (broad-only / no overlap) are dropped...
    assert RADIO["title"] not in titles
    assert PLANCK["title"] not in titles
    # ...and the relevant low-citation paper ranks first despite its 40 citations.
    assert titles[0] == REL["title"]
    # A broad-but-kept paper sits strictly below the relevant one.
    assert MEDCLS["title"] in titles
    assert titles.index(REL["title"]) < titles.index(MEDCLS["title"])


def test_seminal_broad_only_dropped_phrase_match_kept():
    _sel, _dropped, titles = _select([SEM_BROAD, SEM_PHRASE, REL])
    assert SEM_BROAD["title"] not in titles      # seminal w/ only a broad term: dropped
    assert SEM_PHRASE["title"] in titles         # seminal w/ a real phrase match: kept
    assert REL["title"] in titles


def test_phrase_rich_relevant_survives_truncation():
    big = "filler " * 400
    radio = {**RADIO, "abstract": "radiocarbon calibration " + big}
    medcls = {**MEDCLS, "abstract": "classification deep learning " + big}
    _sel, _dropped, titles = _select([radio, medcls, REL], max_chars=400)
    assert REL["title"] in titles                # relevant paper survives a tight budget


def test_relevance_score_phrase_beats_broad_term():
    rel_score, ph, _sp, _br = _relevance_score(
        "probability calibration with random forest", KEYWORDS, PHRASES
    )
    broad_score, ph2, _sp2, _br2 = _relevance_score(
        "a radiocarbon calibration curve", KEYWORDS, PHRASES
    )
    assert ph >= 1 and ph2 == 0
    assert rel_score > broad_score


def test_extract_topic_phrases():
    phrases = _extract_topic_phrases(
        "post-hoc probability calibration with Platt scaling and isotonic regression"
    )
    assert "probability calibration" in phrases
    assert "platt scaling" in phrases
    assert "isotonic regression" in phrases
    # stopword-joined bigrams are excluded
    assert "calibration with" not in phrases


def test_broad_terms_are_downweighted():
    assert "calibration" in _BROAD_TERMS
    assert "platt" not in _BROAD_TERMS and "brier" not in _BROAD_TERMS


def test_specific_term_beats_high_citation_broad_only():
    # Relevance TIER dominates citation: a single specific-term match (low
    # citation) must outrank a high-citation paper matching only broad terms,
    # even several of them (regression for the 0.25*broad tie/overtake bug).
    specific = {  # only the specific word 'platt' (no phrase, no broad term)
        "title": "On the Platt transform for classifier outputs",
        "abstract": "We analyse the Platt transform.",
        "citation_count": 5, "year": 2021, "source": "openalex",
    }
    broad_heavy = {  # seven broad terms, huge citation count, no specific/phrase
        "title": "Deep learning model for classification",
        "abstract": "A deep learning model network for classification analysis and evaluation.",
        "citation_count": 9000, "year": 2020, "source": "openalex",
    }
    _sel, _dropped, titles = _select([broad_heavy, specific])
    assert specific["title"] in titles
    assert titles.index(specific["title"]) < titles.index(broad_heavy["title"])


# --- Stage-5 integration coverage of _execute_literature_screen branches that
# --- helper-only tests miss (a live run exposed a stale-variable bug here). ---


def _build_screen_run(tmp_path, rows):
    from types import SimpleNamespace

    run_dir = tmp_path / "run"
    (run_dir / "stage-04").mkdir(parents=True)
    (run_dir / "stage-04" / "candidates.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    stage_dir = run_dir / "stage-05"
    stage_dir.mkdir()
    cfg = SimpleNamespace(
        research=SimpleNamespace(
            topic="probability calibration of random forests with platt scaling, "
            "isotonic regression and brier score",
            domains=["ml"],
            quality_threshold=7.0,
        )
    )
    return stage_dir, run_dir, cfg


def test_execute_screen_llm_none_backfills_from_selected(tmp_path):
    from researchclaw.adapters import AdapterBundle
    from researchclaw.pipeline.stage_impls._literature import _execute_literature_screen
    from researchclaw.pipeline.stages import StageStatus

    stage_dir, run_dir, cfg = _build_screen_run(tmp_path, [REL, RADIO, MEDCLS, SEM_PHRASE])
    result = _execute_literature_screen(
        stage_dir, run_dir, cfg, AdapterBundle(), llm=None
    )
    assert result.status == StageStatus.DONE
    shortlist_path = stage_dir / "shortlist.jsonl"
    assert shortlist_path.exists()
    titles = [
        json.loads(line)["title"]
        for line in shortlist_path.read_text().splitlines()
        if line.strip()
    ]
    assert titles  # backfilled from the relevance-ranked selected_rows
    assert REL["title"] in titles


def test_execute_screen_empty_llm_shortlist_pauses(tmp_path):
    from researchclaw.adapters import AdapterBundle
    from researchclaw.llm.client import LLMResponse
    from researchclaw.pipeline.stage_impls._literature import _execute_literature_screen
    from researchclaw.pipeline.stages import StageStatus

    class _EmptyShortlistLLM:
        def chat(self, messages, **kwargs):
            return LLMResponse(content='{"shortlist": []}', model="stub")

    stage_dir, run_dir, cfg = _build_screen_run(tmp_path, [REL, RADIO, MEDCLS])
    result = _execute_literature_screen(
        stage_dir, run_dir, cfg, AdapterBundle(), llm=_EmptyShortlistLLM()
    )
    assert result.status == StageStatus.PAUSED
    meta_path = stage_dir / "screen_meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert meta.get("shortlist_size") == 0  # exercises selected_rows; must not crash
