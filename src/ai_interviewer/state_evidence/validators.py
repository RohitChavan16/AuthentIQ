"""Reference-compatible evidence validators matching ``starter-kit/harness/reference.py``.

Never executes candidate repository code (D-007) and never reads working-tree
files in place of committed ``main`` branch git objects (I-4).
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ai_interviewer.models import (
    AnswerAnchor,
    BuildAnchor,
    CodeAnchor,
    CommitAnchor,
    EvidenceAnchor,
    EvidenceItem,
    JobDescriptionAnchor,
    ResumeAnchor,
)

_COMMIT_PATTERN = re.compile(r"[0-9a-f]{7,40}")
_SPACE_RUN = re.compile(r"[ \t\r\n]+")
_FILE_MODES = ("100644", "100755")
MAX_PATH_BYTES = 4096


def normalize(text: str) -> str:
    """Normalize whitespace identically to ``starter-kit/harness/reference.py``."""
    return _SPACE_RUN.sub(" ", text).strip(" ")


def is_commit_id(value: str) -> bool:
    """Return True if *value* is a 7–40 char lowercase hexadecimal commit ID."""
    return isinstance(value, str) and _COMMIT_PATTERN.fullmatch(value) is not None


def path_problem(path: str) -> str | None:
    """Validate repository-relative POSIX path identically to ``reference.py``."""
    if not isinstance(path, str):
        return "it must be a string"
    try:
        encoded = path.encode("utf-8")
    except UnicodeError:
        return "it is not valid Unicode text"
    if len(encoded) > MAX_PATH_BYTES:
        return f"it is longer than {MAX_PATH_BYTES} bytes"
    if "\0" in path:
        return "it must not contain a NUL character"
    if path.startswith("/"):
        return "it must be relative to the repository root, without a leading /"
    for segment in path.split("/"):
        if segment == "":
            return "it must not contain an empty segment (a doubled or trailing /)"
        if segment in (".", ".."):
            return 'it must not contain a "." or ".." segment'
    return None


def _git_env() -> dict[str, str]:
    """Build deterministic isolated git environment matching ``gitutil.py``."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_SYSTEM"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    return env


def _run_git(repo_path: Path, args: Sequence[str]) -> subprocess.CompletedProcess[bytes]:
    """Execute a read-only git command with ``-c safe.directory=*``."""
    command = [
        "git",
        "-c",
        "safe.directory=*",
        "-C",
        str(repo_path),
        "--literal-pathspecs",
        *args,
    ]
    try:
        return subprocess.run(
            command,
            env=_git_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except (OSError, ValueError) as exc:
        reason = f"git could not be started: {exc}".encode("utf-8", "replace")
        return subprocess.CompletedProcess(command, 127, b"", reason)


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating an evidence anchor or evidence item."""

    valid: bool
    reason: str | None = None


class ValidationContext:
    """Read-only reference snapshot for validating evidence anchors against ``main`` and texts."""

    def __init__(
        self,
        repo_paths: Mapping[str, str | Path] | None = None,
        resume_text: str = "",
        jd_text: str = "",
        build_texts: Mapping[str, Sequence[str]] | None = None,
        answers: Mapping[int, str] | None = None,
    ) -> None:
        self._repo_paths: dict[str, Path] = {
            name: Path(path) for name, path in (repo_paths or {}).items()
        }
        self._resume_norm: str = normalize(resume_text)
        self._jd_norm: str = normalize(jd_text)
        self._build_norms: dict[str, tuple[str, ...]] = {
            repo: tuple(normalize(text) for text in texts)
            for repo, texts in (build_texts or {}).items()
        }
        self._answers: dict[int, str] = dict(answers or {})
        self._blobs: dict[tuple[str, str], tuple[int | None, str | None]] = {}
        self._commits: dict[tuple[str, str], str | None] = {}

    @property
    def repo_names(self) -> tuple[str, ...]:
        """Known repository names in deterministic sorted order."""
        return tuple(sorted(self._repo_paths.keys()))

    @property
    def normalized_resume_text(self) -> str:
        """Whitespace-normalized ``resume.txt`` contents."""
        return self._resume_norm

    @property
    def normalized_jd_text(self) -> str:
        """Whitespace-normalized ``job_description.md`` contents."""
        return self._jd_norm

    def normalized_build_texts(self, repo: str) -> tuple[str, ...]:
        """Whitespace-normalized ``build.log`` / ``run_output.txt`` contents for *repo*."""
        return self._build_norms.get(repo, ())

    def has_repo(self, repo: str) -> bool:
        """Return True if *repo* is present in this context."""
        return repo in self._repo_paths

    def set_answer(self, turn: int, answer_text: str) -> None:
        """Record the candidate answer for *turn* (>= 1)."""
        if turn < 1:
            raise ValueError(f"Turn must be >= 1, got {turn}")
        self._answers[turn] = answer_text

    def get_answer(self, turn: int) -> str | None:
        """Return raw recorded answer for *turn*, or None if not yet recorded."""
        return self._answers.get(turn)

    def current_turn(self) -> int:
        """Return highest recorded turn number, or 0 if no answers exist."""
        return max(self._answers.keys(), default=0)

    def line_count(self, repo: str, path: str) -> tuple[int | None, str | None]:
        """Return ``(line_count, None)`` on ``main`` or ``(None, reason)`` matching ``reference.py``."""
        key = (repo, path)
        if key not in self._blobs:
            self._blobs[key] = self._compute_line_count(repo, path)
        return self._blobs[key]

    def _compute_line_count(self, repo: str, path: str) -> tuple[int | None, str | None]:
        repo_path = self._repo_paths.get(repo)
        if repo_path is None or not repo_path.is_dir():
            return None, f"repository {repo!r} path is unavailable"

        listed = _run_git(repo_path, ["ls-tree", "-z", "main", "--", path])
        if listed.returncode != 0:
            err = listed.stderr.decode("utf-8", "replace").strip()
            return None, err or "git ls-tree failed on branch main"

        entries = [entry for entry in listed.stdout.split(b"\0") if entry]
        entry_path = path.encode("utf-8")
        match: list[bytes] | None = None
        for entry in entries:
            meta, _tab, name = entry.partition(b"\t")
            if name == entry_path:
                match = meta.split(b" ")
                break
        if match is None:
            return None, "there is no such file on the branch main"

        mode = match[0].decode("ascii", "replace")
        if mode not in _FILE_MODES:
            kinds = {
                "120000": "a symbolic link",
                "160000": "a submodule",
                "040000": "a directory",
            }
            return None, f"it is {kinds.get(mode, 'not a regular file')}, not a regular file"

        blob = _run_git(repo_path, ["cat-file", "blob", "main:" + path])
        if blob.returncode != 0:
            return None, "git could not read the file"

        lines = blob.stdout.split(b"\n")
        if lines[-1] == b"":
            lines.pop()
        return len(lines), None

    def commit_problem(self, repo: str, commit: str) -> str | None:
        """Return None if *commit* resolves as ancestor of ``main``, else an error reason."""
        key = (repo, commit)
        if key not in self._commits:
            self._commits[key] = self._compute_commit_problem(repo, commit)
        return self._commits[key]

    def _compute_commit_problem(self, repo: str, commit: str) -> str | None:
        repo_path = self._repo_paths.get(repo)
        if repo_path is None or not repo_path.is_dir():
            return f"repository {repo!r} path is unavailable"

        found = _run_git(repo_path, ["rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"])
        full = found.stdout.decode("ascii", "replace").strip()
        if found.returncode != 0 or not full:
            return "it does not name exactly one commit of this repository"

        reachable = _run_git(repo_path, ["merge-base", "--is-ancestor", full, "main"])
        if reachable.returncode != 0:
            return "the commit is not part of the history of main"
        return None

    def read_anchor_content(
        self,
        anchor: EvidenceAnchor,
        *,
        max_bytes: int = 16384,
    ) -> tuple[str | None, bool, str | None]:
        """Resolve trusted content for *anchor* from ``main`` or recorded texts.

        Returns ``(content, is_truncated, error_reason)``.
        """
        vr = validate_anchor(anchor, self, in_brief=False)
        if not vr.valid:
            return None, False, vr.reason

        if isinstance(anchor, CodeAnchor):
            repo_path = self._repo_paths.get(anchor.repo)
            if repo_path is None or not repo_path.is_dir():
                return None, False, f"repository {anchor.repo!r} path is unavailable"
            blob = _run_git(repo_path, ["cat-file", "blob", f"main:{anchor.path}"])
            if blob.returncode != 0:
                return None, False, "git could not read the file"
            text = blob.stdout.decode("utf-8", "replace")
            lines = text.splitlines()
            sliced = "\n".join(lines[anchor.start_line - 1 : anchor.end_line])
            encoded = sliced.encode("utf-8", "replace")
            if len(encoded) > max_bytes:
                truncated = encoded[:max_bytes].decode("utf-8", "ignore")
                return truncated, True, None
            return sliced, False, None

        if isinstance(anchor, CommitAnchor):
            repo_path = self._repo_paths.get(anchor.repo)
            if repo_path is None or not repo_path.is_dir():
                return None, False, f"repository {anchor.repo!r} path is unavailable"
            shown = _run_git(repo_path, ["show", "--stat", "--no-color", anchor.commit])
            if shown.returncode != 0:
                return None, False, "git could not read commit"
            text = shown.stdout.decode("utf-8", "replace")
            encoded = text.encode("utf-8", "replace")
            if len(encoded) > max_bytes:
                truncated = encoded[:max_bytes].decode("utf-8", "ignore")
                return truncated, True, None
            return text, False, None

        if isinstance(anchor, BuildAnchor):
            if anchor.quote is not None:
                return anchor.quote, False, None
            joined = "\n".join(self.normalized_build_texts(anchor.repo))
            if not joined:
                return None, False, f"No build output available for {anchor.repo!r}"
            encoded = joined.encode("utf-8", "replace")
            if len(encoded) > max_bytes:
                return encoded[:max_bytes].decode("utf-8", "ignore"), True, None
            return joined, False, None

        if isinstance(anchor, (ResumeAnchor, JobDescriptionAnchor, AnswerAnchor)):
            return anchor.quote, False, None

        return None, False, f"Unsupported anchor type: {type(anchor).__name__}"


def _validate_quote_against_sources(
    quote: str,
    sources: Sequence[str],
    source_name: str,
) -> ValidationResult:
    norm_quote = normalize(quote)
    if not norm_quote:
        return ValidationResult(False, f"Quote for {source_name} normalizes to empty")
    if any(norm_quote in src for src in sources):
        return ValidationResult(True)
    return ValidationResult(
        False,
        f"Quote {norm_quote!r} was not found in {source_name} (case-sensitive normalized match)",
    )


def validate_anchor(
    anchor: EvidenceAnchor,
    context: ValidationContext,
    *,
    in_brief: bool = False,
) -> ValidationResult:
    """Validate one ``EvidenceAnchor`` against *context* using ``reference.py`` semantics."""
    if isinstance(anchor, CodeAnchor):
        if not context.has_repo(anchor.repo):
            return ValidationResult(False, f"Unknown repository {anchor.repo!r} in code anchor")
        path_err = path_problem(anchor.path)
        if path_err is not None:
            return ValidationResult(False, f"Invalid code path {anchor.path!r}: {path_err}")
        if anchor.start_line < 1 or anchor.end_line < anchor.start_line:
            return ValidationResult(
                False,
                f"Invalid line range {anchor.start_line}..{anchor.end_line}",
            )
        count, err = context.line_count(anchor.repo, anchor.path)
        if count is None:
            return ValidationResult(
                False,
                f"Cannot resolve {anchor.path!r} on main of {anchor.repo!r}: {err}",
            )
        if anchor.end_line > count:
            return ValidationResult(
                False,
                f"Lines {anchor.start_line}..{anchor.end_line} exceed {count} lines in {anchor.path!r}",
            )
        return ValidationResult(True)

    if isinstance(anchor, CommitAnchor):
        if not context.has_repo(anchor.repo):
            return ValidationResult(False, f"Unknown repository {anchor.repo!r} in commit anchor")
        if not is_commit_id(anchor.commit):
            return ValidationResult(False, f"Invalid commit hash {anchor.commit!r}")
        err = context.commit_problem(anchor.repo, anchor.commit)
        if err is not None:
            return ValidationResult(
                False,
                f"Commit {anchor.commit!r} invalid in {anchor.repo!r}: {err}",
            )
        return ValidationResult(True)

    if isinstance(anchor, BuildAnchor):
        if not context.has_repo(anchor.repo):
            return ValidationResult(False, f"Unknown repository {anchor.repo!r} in build anchor")
        if anchor.quote is None:
            return ValidationResult(True)
        return _validate_quote_against_sources(
            anchor.quote,
            context.normalized_build_texts(anchor.repo),
            f"build_results[{anchor.repo!r}]",
        )

    if isinstance(anchor, AnswerAnchor):
        if in_brief:
            return ValidationResult(
                False,
                "Answer evidence is forbidden inside brief context",
            )
        raw_answer = context.get_answer(anchor.turn)
        if raw_answer is None:
            return ValidationResult(
                False,
                f"Turn {anchor.turn} has not been recorded yet",
            )
        norm_answer = normalize(raw_answer)
        if not norm_answer:
            return ValidationResult(
                False,
                f"Turn {anchor.turn} answer is empty and cannot be quoted",
            )
        return _validate_quote_against_sources(
            anchor.quote,
            (norm_answer,),
            f"answer turn {anchor.turn}",
        )

    if isinstance(anchor, ResumeAnchor):
        return _validate_quote_against_sources(
            anchor.quote,
            (context.normalized_resume_text,),
            "resume.txt",
        )

    if isinstance(anchor, JobDescriptionAnchor):
        return _validate_quote_against_sources(
            anchor.quote,
            (context.normalized_jd_text,),
            "job_description.md",
        )

    return ValidationResult(False, f"Unsupported anchor type: {type(anchor).__name__}")


def validate_evidence_item(
    item: EvidenceItem,
    context: ValidationContext,
    *,
    in_brief: bool = False,
) -> ValidationResult:
    """Validate an ``EvidenceItem`` and every anchor attached to it."""
    if not isinstance(item, EvidenceItem):
        return ValidationResult(False, f"Expected EvidenceItem, got {type(item).__name__}")
    if not item.anchors:
        return ValidationResult(False, f"EvidenceItem {item.evidence_id!r} has no anchors")
    if in_brief and (item.source_type == "answer" or item.turn_index is not None):
        return ValidationResult(
            False,
            f"EvidenceItem {item.evidence_id!r} cites answer/turn inside brief context",
        )
    if item.turn_index is not None:
        if context.get_answer(item.turn_index) is None:
            return ValidationResult(
                False,
                f"EvidenceItem {item.evidence_id!r} cites unrecorded turn_index={item.turn_index}",
            )

    for idx, anchor in enumerate(item.anchors):
        res = validate_anchor(anchor, context, in_brief=in_brief)
        if not res.valid:
            return ValidationResult(
                False,
                f"EvidenceItem {item.evidence_id!r} anchor[{idx}] failed: {res.reason}",
            )
    if item.source_type == "answer" and item.grounding is None:
        return ValidationResult(
            False,
            f"EvidenceItem {item.evidence_id!r} (source_type='answer') requires validated fact grounding",
        )
    if item.grounding is not None:
        if not item.grounding.structural_valid:
            return ValidationResult(
                False,
                f"EvidenceItem {item.evidence_id!r} has structurally invalid fact grounding: "
                f"{item.grounding.structural_status}",
            )
        if not item.grounding.assessable or item.grounding.semantic_status not in (
            "supported",
            "partially_supported",
        ):
            return ValidationResult(
                False,
                f"EvidenceItem {item.evidence_id!r} has non-assessable fact grounding: "
                f"{item.grounding.semantic_status}",
            )
        if item.grounding.semantic_status == "partially_supported" and item.strength == "strong":
            return ValidationResult(
                False,
                f"EvidenceItem {item.evidence_id!r} cannot claim strong evidence for partially_supported fact",
            )
    return ValidationResult(True)


__all__ = [
    "MAX_PATH_BYTES",
    "ValidationContext",
    "ValidationResult",
    "is_commit_id",
    "normalize",
    "path_problem",
    "validate_anchor",
    "validate_evidence_item",
]
