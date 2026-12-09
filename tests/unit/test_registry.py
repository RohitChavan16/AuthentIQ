"""Unit tests for the centralized heuristics registry (T-1.2)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from ai_interviewer.models import HeuristicRecord
from ai_interviewer.registry import (
    REGISTRY,
    RETIRED_HEURISTIC_IDS,
    UNMEASURED_RAW_VALUE,
    HeuristicDefinition,
    HeuristicRegistry,
    export_for_report,
    get,
    is_measured_record,
)
from ai_interviewer.utils.hashing import canonical_json

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_SCHEMA_PATH = REPO_ROOT / "starter-kit" / "schemas" / "report.schema.json"

EXPECTED_ACTIVE_IDS = (
    "H-01",
    "H-02",
    "H-03",
    "H-04",
    "H-05",
    "H-06",
    "H-07",
    "H-08",
    "H-09",
    "H-11",
)
FORBIDDEN_VERDICT_LABELS = frozenset({"Author", "Not Author", "Inconclusive"})


def test_all_documented_active_heuristics_registered_once() -> None:
    """Active heuristics H-01..H-09 and H-11 are registered exactly once."""
    ids = REGISTRY.ids()
    assert ids == EXPECTED_ACTIVE_IDS
    assert len(ids) == len(set(ids)) == 10
    assert len(REGISTRY.all()) == 10


def test_retired_tier_weight_heuristic_is_absent() -> None:
    """H-10 (retired tier weights per D-019) is excluded and cannot be registered."""
    assert "H-10" in RETIRED_HEURISTIC_IDS
    assert "H-10" not in REGISTRY.ids()

    with pytest.raises(KeyError, match="retired"):
        get("H-10")

    retired_def = HeuristicDefinition(
        heuristic_id="H-10",
        name="Ranking tier weights",
        raw_signal="tier weights",
        threshold="none",
        verdict_effect="retired",
        source="D-019",
    )
    with pytest.raises(ValueError, match="retired"):
        HeuristicRegistry([retired_def])


def test_every_active_heuristic_can_be_retrieved_by_id() -> None:
    """get(id) returns the matching HeuristicDefinition for every active ID."""
    for heuristic_id in EXPECTED_ACTIVE_IDS:
        entry = get(heuristic_id)
        assert isinstance(entry, HeuristicDefinition)
        assert entry.heuristic_id == heuristic_id

    # H-09 remains present as optional until E-03/E-05/T-6.4 evaluation.
    assert get("H-09").optional is True


def test_unknown_id_raises_key_error() -> None:
    """Unknown heuristic IDs fail explicitly with KeyError."""
    with pytest.raises(KeyError, match="Unknown heuristic ID"):
        get("H-99")

    with pytest.raises(KeyError):
        get("")


def test_export_for_report_fields_types_and_report_schema_alignment() -> None:
    """Exported entries contain exact 5 report fields with valid schema types."""
    schema = json.loads(REPORT_SCHEMA_PATH.read_text(encoding="utf-8"))
    item_schema = schema["properties"]["heuristics"]["items"]
    expected_keys = set(item_schema["required"])
    assert expected_keys == {"name", "raw_value", "threshold", "verdict", "source"}

    exported = export_for_report()
    assert len(exported) == 10

    for entry in exported:
        assert set(entry.keys()) == expected_keys
        for text_key in ("name", "verdict", "source"):
            val = entry[text_key]
            assert isinstance(val, str)
            assert val.strip()
        for scalar_key in ("raw_value", "threshold"):
            val = entry[scalar_key]
            assert not isinstance(val, bool)
            assert isinstance(val, (int, float, str))
            if isinstance(val, float):
                assert math.isfinite(val)
            else:
                assert not isinstance(val, str) or val.strip()


def test_exported_verdicts_never_equal_overall_verdict_labels() -> None:
    """Exported verdict text is descriptive and never Author/Not Author/Inconclusive."""
    for entry in export_for_report():
        assert entry["verdict"] not in FORBIDDEN_VERDICT_LABELS

    for forbidden in FORBIDDEN_VERDICT_LABELS:
        with pytest.raises(ValidationError):
            HeuristicDefinition(
                heuristic_id="H-01",
                name="Test",
                raw_signal="sig",
                threshold="TBD",
                verdict_effect=forbidden,
                source="Provisional",
            )
        with pytest.raises(ValidationError):
            REGISTRY.build_record("H-01", 0.5, forbidden)


def test_provisional_provenance_and_symbolic_thresholds_preserved_honestly() -> None:
    """All active entries preserve exact documented TBD/symbolic thresholds as strings."""
    expected_thresholds = {
        "H-01": "TBD",
        "H-02": "TBD",
        "H-03": "TBD",
        "H-04": "TBD (w_s > w_m > w_w)",
        "H-05": "TBD",
        "H-06": "TBD (THETA_NA > THETA_A)",
        "H-07": "TBD",
        "H-08": "TBD (<= 10)",
        "H-09": "TBD",
        "H-11": "TBD (E-11/E-12)",
    }

    for entry in REGISTRY.all():
        assert entry.calibrated is False
        assert isinstance(entry.threshold, str)
        assert not isinstance(entry.threshold, (int, float))
        assert entry.threshold == expected_thresholds[entry.heuristic_id]
        if entry.heuristic_id == "H-11":
            assert entry.source == "Engineering resource cap"
        else:
            assert entry.source.startswith("Provisional")


def test_unmeasured_placeholders_distinguishable_and_blocked_in_build_record() -> None:
    """Downstream code can distinguish unmeasured placeholders from measured signals."""
    default_exported = export_for_report()
    for entry in default_exported:
        assert entry["raw_value"] == UNMEASURED_RAW_VALUE
        assert is_measured_record(entry) is False

    measured_record = REGISTRY.build_record(
        heuristic_id="H-03",
        raw_value=0.25,
        verdict_text="normal commit distribution",
    )
    assert is_measured_record(measured_record) is True
    assert is_measured_record(export_for_report([measured_record])[0]) is True

    # build_record rejects placeholder sentinel values so callers cannot fake measurements.
    with pytest.raises(ValueError, match="reserved"):
        REGISTRY.build_record("H-01", UNMEASURED_RAW_VALUE, "some verdict")

    with pytest.raises(ValueError, match="reserved"):
        REGISTRY.build_record("H-01", 0.5, "not evaluated (placeholder)")


def test_export_rejects_duplicate_records_and_sorts_deterministically() -> None:
    """export_for_report(records) rejects duplicate IDs and sorts by heuristic_id."""
    rec_h01 = REGISTRY.build_record("H-01", 0.91, "exact repo match")
    rec_h03 = REGISTRY.build_record("H-03", 0.25, "normal commit distribution")
    rec_h08 = REGISTRY.build_record("H-08", 6, "minimum turns reached")

    # Duplicate heuristic_id must be rejected.
    rec_h01_dup = REGISTRY.build_record("H-01", 0.40, "ambiguous match")
    with pytest.raises(ValueError, match="Duplicate heuristic ID"):
        export_for_report([rec_h01, rec_h03, rec_h01_dup])

    # Regardless of input order, output is deterministically sorted by heuristic_id.
    forward = export_for_report([rec_h01, rec_h03, rec_h08])
    reversed_input = export_for_report([rec_h08, rec_h03, rec_h01])
    shuffled_input = export_for_report([rec_h03, rec_h08, rec_h01])

    assert forward == reversed_input == shuffled_input
    assert [item["name"] for item in forward] == [
        "Repository match score",
        "Bulk commit file share",
        "MIN_Q",
    ]


def test_export_with_measured_heuristic_records_and_round_trip() -> None:
    """Measured HeuristicRecord instances validate and map cleanly to report entries."""
    record = REGISTRY.build_record(
        heuristic_id="H-03",
        raw_value=0.25,
        verdict_text="normal commit distribution",
    )
    assert isinstance(record, HeuristicRecord)
    assert record.name == "Bulk commit file share"
    assert record.threshold == "TBD"
    assert record.source == "Provisional — check against genuine repos"

    exported = export_for_report([record])
    assert exported == [
        {
            "name": "Bulk commit file share",
            "raw_value": 0.25,
            "threshold": "TBD",
            "verdict": "normal commit distribution",
            "source": "Provisional — check against genuine repos",
        }
    ]

    # Retired or unknown HeuristicRecords cannot be exported via the registry.
    retired_record = HeuristicRecord(
        heuristic_id="H-10",
        name="Tier weights",
        raw_value=1,
        threshold="none",
        verdict_text="retired",
        source="D-019",
    )
    with pytest.raises(KeyError, match="retired"):
        export_for_report([retired_record])


def test_export_is_deterministic_across_repeated_calls() -> None:
    """Repeated export_for_report() calls produce identical ordered output."""
    first = export_for_report()
    second = export_for_report()
    assert first == second
    assert canonical_json(first) == canonical_json(second)


def test_thresholds_centralized_in_registry_only() -> None:
    """No heuristic threshold constants are duplicated outside registry/."""
    src_root = REPO_ROOT / "src" / "ai_interviewer"
    for py_file in src_root.rglob("*.py"):
        if py_file.parent.name == "registry":
            continue
        text = py_file.read_text(encoding="utf-8")
        for token in ("THETA_LEVEL", "THETA_A", "THETA_NA", "Q_OWN_MIN", "MIN_Q"):
            assert token not in text, f"Unexpected heuristic symbol {token} in {py_file}"
