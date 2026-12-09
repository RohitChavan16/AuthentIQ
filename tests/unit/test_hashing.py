"""Unit tests for deterministic canonical JSON and content_hash_id()."""

from __future__ import annotations

import datetime as dt
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from ai_interviewer.models import JobRequirement
from ai_interviewer.utils.hashing import canonical_json, content_hash_id

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
_HEX12_RE = re.compile(r"^[0-9a-f]{12}$")


def test_content_hash_id_format_and_determinism() -> None:
    """IDs are 12 lowercase hex chars and identical for repeated calls."""
    payload = {"project": "tlawng-raft", "area": "ownership", "level": 2}
    id1 = content_hash_id(payload)
    id2 = content_hash_id(payload)

    assert _HEX12_RE.fullmatch(id1)
    assert id1 == id2


def test_different_inputs_produce_different_ids() -> None:
    """Distinct logical inputs yield distinct content hash IDs."""
    id_a = content_hash_id({"req": "Python concurrency", "assessable": True})
    id_b = content_hash_id({"req": "Python concurrency", "assessable": False})
    id_c = content_hash_id({"req": "Distributed consensus", "assessable": True})

    assert len({id_a, id_b, id_c}) == 3


def test_dict_key_order_is_ignored_including_nested() -> None:
    """Dictionary insertion order does not alter canonical JSON or hash ID."""
    left = {
        "b": 2,
        "a": {"y": [1, 2], "x": "hello"},
        "c": True,
    }
    right = {
        "c": True,
        "a": {"x": "hello", "y": [1, 2]},
        "b": 2,
    }

    assert canonical_json(left) == canonical_json(right)
    assert canonical_json(left) == '{"a":{"x":"hello","y":[1,2]},"b":2,"c":true}'
    assert content_hash_id(left) == content_hash_id(right)


def test_list_order_is_preserved() -> None:
    """Reordering list or tuple elements changes the resulting hash ID."""
    id1 = content_hash_id({"items": ["alpha", "beta"]})
    id2 = content_hash_id({"items": ["beta", "alpha"]})
    assert id1 != id2


@pytest.mark.parametrize(
    "bad_float",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_numbers_are_rejected(bad_float: float) -> None:
    """NaN and +/-Infinity raise ValueError at top level and nested inside payloads."""
    with pytest.raises(ValueError, match="Non-finite"):
        content_hash_id(bad_float)

    with pytest.raises(ValueError, match="Non-finite"):
        content_hash_id({"nested": [{"score": bad_float}]})


def test_negative_zero_normalizes_to_zero() -> None:
    """-0.0 and 0.0 serialize identically in canonical JSON."""
    assert canonical_json({"v": -0.0}) == canonical_json({"v": 0.0})
    assert content_hash_id({"v": -0.0}) == content_hash_id({"v": 0.0})


def test_unordered_sets_and_unsupported_types_rejected() -> None:
    """Sets, non-string dict keys, and wall-clock/custom objects raise TypeError."""
    with pytest.raises(TypeError, match="Unordered collection"):
        content_hash_id({"tags": {"python", "git"}})

    with pytest.raises(TypeError, match="Unordered collection"):
        content_hash_id(frozenset(["a", "b"]))

    with pytest.raises(TypeError, match="str keys"):
        content_hash_id({1: "one"})

    with pytest.raises(TypeError, match="Unsupported type"):
        content_hash_id({"ts": dt.datetime(2026, 1, 1)})


def test_pydantic_model_hashes_identically_to_payload() -> None:
    """Pydantic models normalize cleanly and match their equivalent dict."""
    req = JobRequirement(
        req_id="abc123def456",
        text="Build concurrent services in Python",
        jd_quote="Build concurrent services in Python",
        assessable=True,
        skills=["python", "asyncio"],
    )
    assert content_hash_id(req) == content_hash_id(req.model_dump(mode="python"))


def test_hash_stability_across_subprocesses_and_hashseeds() -> None:
    """Identical payload produces identical ID across separate Python processes."""
    script = (
        "from ai_interviewer.utils.hashing import content_hash_id; "
        "print(content_hash_id({'z': [3, 2, 1], 'a': {'k': 'val', 'n': 42}}))"
    )
    outputs = []
    for seed in ("1", "42", "999999"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(proc.stdout.strip())

    assert len(set(outputs)) == 1
    assert _HEX12_RE.fullmatch(outputs[0])
