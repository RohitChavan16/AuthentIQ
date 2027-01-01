"""Repository profiler combining T-2.2/T-2.3 facts with bounded MT-05 extraction (``repo_intel.profiler``).

Produces a structured ``ProjectProfile`` per repository by combining:
1. Deterministic T-2.2 Git/build inspection and T-2.3 scanning/parsing/ranking.
2. Explainable multi-signal deterministic decision discovery across 5 categories
   (entry points, storage/DB, concurrency/async, API routes, test infrastructure).
3. At most 1--2 narrow quarantined ``MT-05`` (``decision_label``) calls via ``LLMGateway``
   over top-ranked committed ``main`` code excerpts.
4. Strict provenance mapping and ``state_evidence`` verification of every emitted
   ``CodeSymbol`` and ``DecisionCandidate`` against committed ``main`` blobs.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from ai_interviewer.ingest.loader import IngestLimits
from ai_interviewer.ingest.scrubber import IdentityTokens
from ai_interviewer.llm_gateway.gateway import GatewayResponse, LLMGateway
from ai_interviewer.llm_gateway.prompts import build_prompt
from ai_interviewer.llm_gateway.tasks import (
    MT05Input,
    MT05Output,
    RankedExcerpt,
    get_task,
)
from ai_interviewer.models import (
    BuildFacts,
    BuildResultInput,
    CodeAnchor,
    CodeSymbol,
    GitFacts,
    NonEmptyText,
    RepoInput,
    Repository,
)
from ai_interviewer.repo_intel.build_inspector import (
    BuildInspectionResult,
    inspect_build_result,
    unknown_build_facts,
)
from ai_interviewer.repo_intel.git_inspector import (
    GitInspectionResult,
    _RepoIntelModel,
    inspect_git_repo,
)
from ai_interviewer.repo_intel.graph_ranker import (
    GraphRankResult,
    RankedFileScore,
    rank_repository_graph,
)
from ai_interviewer.repo_intel.parser import (
    ParsedFileResult,
    RepoParseResult,
    parse_repository,
)
from ai_interviewer.repo_intel.relationships import (
    RelationshipIndex,
    build_relationship_index,
)
from ai_interviewer.repo_intel.scanner import (
    DEFAULT_H11_CAPS,
    REPO_SOFT_TIMEOUT_SECONDS,
    TOTAL_REPO_TIMEOUT_SECONDS,
    H11ResourceCaps,
    RepoScanResult,
    ScannedFile,
    scan_repository,
)
from ai_interviewer.state_evidence.validators import ValidationContext, validate_anchor
from ai_interviewer.utils.hashing import content_hash_id

class _DynamicStderrHandler(logging.StreamHandler):
    """StreamHandler that always writes to the current ``sys.stderr``."""

    def __init__(self) -> None:
        super().__init__()

    @property
    def stream(self):  # type: ignore[override]
        return sys.stderr

    @stream.setter
    def stream(self, _value: object) -> None:
        return


_LOGGER = logging.getLogger("ai_interviewer.repo_intel.profiler")
if not any(isinstance(h, _DynamicStderrHandler) for h in _LOGGER.handlers):
    _handler = _DynamicStderrHandler()
    _handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    _LOGGER.addHandler(_handler)
_LOGGER.setLevel(logging.INFO)
_LOGGER.propagate = False

MAX_MT05_CALLS_PER_REPO = 2
MAX_EXCERPTS_PER_MT05_CALL = 20
MAX_EXCERPT_LINES = 30
MAX_EXCERPT_CHARS = 1200
DEFAULT_MT05_MAX_PROMPT_TOKENS = 1800
MIN_MT05_MAX_PROMPT_TOKENS = 256
MAX_MT05_PROMPT_CHARS_FALLBACK = 8000
MAX_RULE_HITS_PER_CATEGORY_PER_FILE = 2
MAX_DETERMINISTIC_CANDIDATES_PER_REPO = 30

_IMPORT_OR_COMMENT_LINE_RE = re.compile(
    r"^\s*(?:from\s+\S+\s+import\b|import\s+\S|using\s+(?:namespace\s+)?\S+|#include\b|//|/\*|\*(?:\s|$)|#(?!\[))"
)

_ALLOWED_REPOSITORY_LIMITS = frozenset(
    {
        "unsupported_language",
        "truncated",
        "timeout",
        "no_git",
        "limited_analysis",
        "broken",
    }
)

DecisionCategory = Literal[
    "entry_point",
    "storage_db",
    "concurrency_async",
    "api_routes",
    "test_infrastructure",
    "architecture_pattern",
    "dependency_import",
    "other",
]

# Multi-signal code patterns: require concrete usage/definition syntax, never imports alone.
_ENTRY_POINT_LINE_RE = re.compile(
    r"(?:if\s+__name__\s*==\s*['\"]__main__['\"]\s*:|"
    r"\b(?:argparse\.ArgumentParser|click\.(?:command|group)|flag\.Parse|cobra\.Command)\b|"
    r"(?:http\.)?createServer\s*\(|"
    r"\b(?:HTTPServer|ThreadingHTTPServer)\s*\(|"
    r"\bapp\.listen\s*\(|\bserver\.listen\s*\(|"
    r"\bServerBootstrap\b)"
)

_STORAGE_DB_LINE_RE = re.compile(
    r"(?:\bsqlite3\.connect\s*\(|\bpsycopg2?\.connect\s*\(|\basyncpg\.create_pool\s*\(|"
    r"\b(?:CREATE\s+TABLE|INSERT\s+INTO|SELECT\s+.+\s+FROM|UPDATE\s+\S+\s+SET|DELETE\s+FROM)\b|"
    r"\.(?:execute|executemany)\s*\(|"
    r"\bfs\.(?:readFileSync|writeFileSync|appendFileSync|promises\.(?:readFile|writeFile))\s*\(|"
    r"\b(?:FileWriter|BufferedWriter|FileReader|BufferedReader|Files\.(?:readString|writeString))\b|"
    r"\b(?:std::(?:i|o|f)fstream|fopen\s*\(|fsync\s*\()|"
    r"\b(?:wal_(?:append|write|replay|recover)|Wal::|write_wal|append_log)\b)",
    re.IGNORECASE,
)

_CONCURRENCY_ASYNC_LINE_RE = re.compile(
    r"(?:^\s*async\s+(?:def|function)\b|\bawait\s+[A-Za-z_]|"
    r"\basyncio\.(?:run|gather|create_task|Lock|Queue|Event)\b|"
    r"\bthreading\.(?:Thread|Lock|RLock|Event|Condition)\b|\bThreadPoolExecutor\b|"
    r"\bnew\s+Promise\s*\(|\bPromise\.(?:all|race|allSettled)\s*\(|"
    r"\b(?:CompletableFuture|ExecutorService|Executors\.|synchronized\s*\()|"
    r"\bstd::(?:thread|mutex|shared_mutex|lock_guard|unique_lock|atomic)\b|\bpthread_\w+|"
    r"\btokio::|\bArc\s*<\s*Mutex\b|^\s*go\s+[A-Za-z_][A-Za-z0-9_.]*\s*\()"
)

_API_ROUTES_LINE_RE = re.compile(
    r"(?:@(?:app|router|bp)\.(?:route|get|post|put|delete|patch)\s*\(|"
    r"\b(?:app|router|server)\.(?:get|post|put|delete|patch|use)\s*\(\s*['\"/]|"
    r"\bdef\s+do_(?:GET|POST|PUT|DELETE|HEAD)\s*\(|"
    r"\b(?:BaseHTTPRequestHandler|HttpHandler|HttpServer\.create|http\.HandleFunc|createContext)\b|"
    r"\b(?:@(?:RestController|RequestMapping|GetMapping|PostMapping))\b|"
    r"\b(?:req|request)\.(?:method|url|path)\s*===?)"
)

_TEST_INFRA_LINE_RE = re.compile(
    r"(?:\bunittest\.TestCase\b|\bdef\s+test_[A-Za-z0-9_]+\s*\(|"
    r"\b(?:describe|it|test)\s*\(\s*['\"]|@Test\b|"
    r"\bfunc\s+Test[A-Z0-9_]\w*\s*\(|#\[test\]|"
    r"\b(?:assertEqual|assertTrue|assertFalse|assertRaises|assertEquals|assertThrows)\s*\(|"
    r"\bassert\.(?:strictEqual|deepStrictEqual|ok|throws|equal)\s*\(|"
    r"\bTEST(?:_F)?\s*\()"
)


class DecisionCandidate(_RepoIntelModel):
    """Architectural or implementation decision candidate anchored to committed code."""

    decision_id: NonEmptyText
    repo_name: NonEmptyText
    category: DecisionCategory
    decision_kind: NonEmptyText
    identifier_desc: NonEmptyText
    summary: NonEmptyText
    discovery_method: Literal["deterministic_rule", "mt05_model", "mt05_fallback"]
    rule_id: str | None = None
    excerpt_id: str | None = None
    code_anchor: CodeAnchor | None = None
    verified: bool = False
    rejection_reason: str | None = None


class RankedExcerptProvenance(_RepoIntelModel):
    """Trusted source mapping for one excerpt supplied to MT-05."""

    excerpt_id: NonEmptyText
    repo_name: NonEmptyText
    path: NonEmptyText
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    source_type: Literal["code", "repo_text"] = "code"
    is_untrusted_data: Literal[True] = True
    selection_reason: NonEmptyText


class ProjectProfile(_RepoIntelModel):
    """Complete verified repository profile combining T-2.2, T-2.3, and T-2.4."""

    repo_name: NonEmptyText
    repository: Repository
    symbols: tuple[CodeSymbol, ...] = ()
    decisions: tuple[DecisionCandidate, ...] = ()
    rejected_candidates: tuple[DecisionCandidate, ...] = ()
    ranked_files: tuple[RankedFileScore, ...] = ()
    excerpt_provenance: tuple[RankedExcerptProvenance, ...] = ()
    deterministic_discovered_count: int = Field(default=0, ge=0)
    mt05_returned_count: int = Field(default=0, ge=0)
    verified_symbol_count: int = Field(default=0, ge=0)
    rejected_symbol_count: int = Field(default=0, ge=0)
    verified_anchor_count: int = Field(default=0, ge=0)
    rejected_anchor_count: int = Field(default=0, ge=0)
    mt05_calls_made: int = Field(default=0, ge=0, le=MAX_MT05_CALLS_PER_REPO)
    mt05_fallback_used: bool = False
    mt05_error_reasons: tuple[str, ...] = ()
    build_discrepancies: tuple[str, ...] = ()
    build_log_status: str = "missing"
    run_output_status: str | None = None
    truncated: bool = False
    limited_analysis: bool = False
    limits_triggered: tuple[str, ...] = ()
    resolved_relationship_count: int = Field(default=0, ge=0)
    unresolved_reference_count: int = Field(default=0, ge=0)
    relationship_index: RelationshipIndex | None = None
    errors: tuple[str, ...] = ()
    elapsed_seconds: float = Field(default=0.0, ge=0.0)


def _split_lines_like_reference(content_bytes: bytes) -> list[str]:
    """Decode UTF-8 safely and split lines identically to ``reference.py``."""
    if not content_bytes:
        return []
    text = content_bytes.decode("utf-8", errors="replace")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _covering_symbol(
    parsed_file: ParsedFileResult,
    line_no: int,
) -> CodeSymbol | None:
    """Return the narrowest AST definition covering *line_no*, if any."""
    candidates = [
        sym
        for sym in parsed_file.definitions
        if sym.start_line <= line_no <= sym.end_line
    ]
    if not candidates:
        return None
    kind_priority = {
        "function": 0,
        "method": 0,
        "constructor": 0,
        "class": 1,
        "struct": 1,
        "interface": 1,
        "impl": 1,
        "trait": 1,
        "enum": 2,
        "namespace": 3,
        "module": 3,
    }
    return min(
        candidates,
        key=lambda sym: (
            sym.end_line - sym.start_line,
            kind_priority.get(sym.kind, 4),
            sym.start_line,
            sym.name,
            sym.symbol_id,
        ),
    )


def _make_decision_id(
    *,
    repo_name: str,
    category: DecisionCategory,
    decision_kind: str,
    identifier_desc: str,
    discovery_method: str,
    anchor: CodeAnchor | None,
) -> str:
    return content_hash_id(
        {
            "repo_name": repo_name,
            "category": category,
            "decision_kind": decision_kind,
            "identifier_desc": identifier_desc,
            "discovery_method": discovery_method,
            "anchor": anchor.model_dump(mode="python") if anchor is not None else None,
        }
    )


def discover_deterministic_decisions(
    parse_result: RepoParseResult,
    scan_result: RepoScanResult,
) -> tuple[DecisionCandidate, ...]:
    """Discover multi-signal architectural/implementation decision candidates on ``main``.

    Covers the five T-2.4 categories (``entry_point``, ``storage_db``,
    ``concurrency_async``, ``api_routes``, ``test_infrastructure``) without ever
    using imports alone as proof or executing candidate files.
    """
    repo_name = parse_result.repo_name
    parsed_by_path = {f.path: f for f in parse_result.files}
    scanned_by_path = {f.path: f for f in scan_result.selected_files}

    discovered: list[DecisionCandidate] = []
    seen_spans: set[tuple[DecisionCategory, str, int, int, str]] = set()

    def _record_candidate(
        *,
        category: DecisionCategory,
        decision_kind: str,
        rule_id: str,
        path: str,
        start_line: int,
        end_line: int,
        identifier_desc: str,
        summary: str,
    ) -> None:
        key = (category, path, start_line, end_line, identifier_desc)
        if key in seen_spans:
            return
        seen_spans.add(key)
        anchor = CodeAnchor(
            repo=repo_name,
            path=path,
            start_line=start_line,
            end_line=end_line,
        )
        discovered.append(
            DecisionCandidate(
                decision_id=_make_decision_id(
                    repo_name=repo_name,
                    category=category,
                    decision_kind=decision_kind,
                    identifier_desc=identifier_desc,
                    discovery_method="deterministic_rule",
                    anchor=anchor,
                ),
                repo_name=repo_name,
                category=category,
                decision_kind=decision_kind,
                identifier_desc=identifier_desc,
                summary=summary,
                discovery_method="deterministic_rule",
                rule_id=rule_id,
                code_anchor=anchor,
                verified=False,
            )
        )

    rule_specs: tuple[tuple[DecisionCategory, str, str, re.Pattern[str], str], ...] = (
        (
            "entry_point",
            "application_entry_point",
            "RULE-ENTRY-01",
            _ENTRY_POINT_LINE_RE,
            "Entry-point execution or server startup handler detected",
        ),
        (
            "storage_db",
            "storage_or_database",
            "RULE-STORAGE-01",
            _STORAGE_DB_LINE_RE,
            "Persistence, database query, or file/WAL I/O operation detected",
        ),
        (
            "concurrency_async",
            "concurrency_or_async",
            "RULE-CONC-01",
            _CONCURRENCY_ASYNC_LINE_RE,
            "Asynchronous execution, threading, or synchronization primitive detected",
        ),
        (
            "api_routes",
            "api_route_handler",
            "RULE-API-01",
            _API_ROUTES_LINE_RE,
            "HTTP/API route registration or request handler detected",
        ),
        (
            "test_infrastructure",
            "test_suite_infrastructure",
            "RULE-TEST-01",
            _TEST_INFRA_LINE_RE,
            "Automated test case or assertion framework usage detected",
        ),
    )

    for path in sorted(parsed_by_path.keys()):
        parsed_file = parsed_by_path[path]
        if parsed_file.analysis_mode not in {"tree_sitter", "lexical_fallback"}:
            continue
        scanned_file = scanned_by_path.get(path)
        if scanned_file is None or not scanned_file.content_bytes:
            continue
        lines = _split_lines_like_reference(scanned_file.content_bytes)
        if not lines:
            continue
        max_line = len(lines)

        # Structural AST entry-point check for explicit `main` symbol definitions.
        entry_hits = 0
        for sym in parsed_file.definitions:
            leaf = sym.name.rsplit(".", 1)[-1]
            if leaf == "main" and sym.kind in {"function", "method"} and sym.end_line <= max_line:
                _record_candidate(
                    category="entry_point",
                    decision_kind="application_entry_point",
                    rule_id="RULE-ENTRY-MAIN",
                    path=path,
                    start_line=sym.start_line,
                    end_line=sym.end_line,
                    identifier_desc=sym.name,
                    summary=f"Defines `{sym.name}` {sym.kind} entry point in `{path}`",
                )
                entry_hits += 1
                if entry_hits >= MAX_RULE_HITS_PER_CATEGORY_PER_FILE:
                    break

        category_counts: dict[DecisionCategory, int] = {"entry_point": entry_hits}
        for line_no, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped or _IMPORT_OR_COMMENT_LINE_RE.match(raw_line):
                continue
            for category, decision_kind, rule_id, pattern, base_summary in rule_specs:
                if category_counts.get(category, 0) >= MAX_RULE_HITS_PER_CATEGORY_PER_FILE:
                    continue
                match = pattern.search(raw_line)
                if match is None:
                    continue
                covering = _covering_symbol(parsed_file, line_no)
                if covering is not None and covering.end_line <= max_line:
                    start_line, end_line = covering.start_line, covering.end_line
                    ident_desc = covering.name
                else:
                    start_line, end_line = line_no, line_no
                    ident_desc = match.group(0).strip()[:80] or path.rsplit("/", 1)[-1]
                _record_candidate(
                    category=category,
                    decision_kind=decision_kind,
                    rule_id=rule_id,
                    path=path,
                    start_line=start_line,
                    end_line=end_line,
                    identifier_desc=ident_desc,
                    summary=f"{base_summary} (`{ident_desc}` in `{path}`)",
                )
                category_counts[category] = category_counts.get(category, 0) + 1

    discovered.sort(
        key=lambda item: (
            item.category,
            item.code_anchor.path if item.code_anchor else "",
            item.code_anchor.start_line if item.code_anchor else 0,
            item.code_anchor.end_line if item.code_anchor else 0,
            item.identifier_desc,
            item.decision_id,
        )
    )
    return tuple(discovered[:MAX_DETERMINISTIC_CANDIDATES_PER_REPO])


def _slice_excerpt_content(
    lines: Sequence[str],
    start_line: int,
    end_line: int,
) -> tuple[str, int, int] | None:
    """Return bounded ``(content, start_line, clamped_end)`` from ``lines``."""
    total_lines = len(lines)
    if total_lines == 0 or start_line < 1 or start_line > total_lines:
        return None
    bounded_end = min(total_lines, max(start_line, end_line), start_line + MAX_EXCERPT_LINES - 1)
    joined = "\n".join(lines[start_line - 1 : bounded_end])
    if len(joined) > MAX_EXCERPT_CHARS:
        joined = joined[:MAX_EXCERPT_CHARS]
    if not joined.strip():
        return None
    return joined, start_line, bounded_end


def _build_ranked_excerpts(
    *,
    repo_name: str,
    parse_result: RepoParseResult,
    scan_result: RepoScanResult,
    graph_rank: GraphRankResult,
    max_excerpts: int,
) -> tuple[list[RankedExcerpt], list[RankedExcerptProvenance]]:
    """Deterministically build up to *max_excerpts* ranked code excerpts on ``main``."""
    if max_excerpts <= 0:
        return [], []

    parsed_by_path = {f.path: f for f in parse_result.files}
    lines_by_path = {
        f.path: _split_lines_like_reference(f.content_bytes)
        for f in scan_result.selected_files
    }

    excerpts: list[RankedExcerpt] = []
    provenance: list[RankedExcerptProvenance] = []
    seen_spans: set[tuple[str, int, int]] = set()
    accepted_spans_by_path: dict[str, list[tuple[int, int]]] = {}
    seen_ids: set[str] = set()

    def _is_redundant_overlap(path: str, s_line: int, e_line: int) -> bool:
        cand_len = e_line - s_line + 1
        if cand_len <= 0:
            return True
        for prev_s, prev_e in accepted_spans_by_path.get(path, ()):
            if prev_s <= s_line and e_line <= prev_e:
                return True
            overlap = min(e_line, prev_e) - max(s_line, prev_s) + 1
            if overlap > 0 and overlap * 2 >= cand_len:
                return True
        return False

    def _try_add(path: str, start_line: int, end_line: int, reason: str) -> None:
        if len(excerpts) >= max_excerpts:
            return
        lines = lines_by_path.get(path)
        if not lines:
            return
        sliced = _slice_excerpt_content(lines, start_line, end_line)
        if sliced is None:
            return
        content, s_line, e_line = sliced
        span_key = (path, s_line, e_line)
        if span_key in seen_spans or _is_redundant_overlap(path, s_line, e_line):
            return
        excerpt_id = content_hash_id(
            {
                "repo": repo_name,
                "path": path,
                "start_line": s_line,
                "end_line": e_line,
            }
        )
        if excerpt_id in seen_ids:
            return
        seen_spans.add(span_key)
        accepted_spans_by_path.setdefault(path, []).append((s_line, e_line))
        seen_ids.add(excerpt_id)
        excerpts.append(
            RankedExcerpt(
                excerpt_id=excerpt_id,
                source_type="code",
                content=content,
            )
        )
        provenance.append(
            RankedExcerptProvenance(
                excerpt_id=excerpt_id,
                repo_name=repo_name,
                path=path,
                start_line=s_line,
                end_line=e_line,
                source_type="code",
                selection_reason=reason,
            )
        )

    # 1. File head/import context for top-ranked code files (capped at 10 files).
    for ranked_file in graph_rank.ranked_files[:10]:
        parsed_file = parsed_by_path.get(ranked_file.path)
        if parsed_file is None or parsed_file.analysis_mode not in {"tree_sitter", "lexical_fallback"}:
            continue
        lines = lines_by_path.get(ranked_file.path, [])
        if lines:
            _try_add(
                ranked_file.path,
                1,
                min(len(lines), 25),
                f"top_ranked_file_head(rank={ranked_file.rank})",
            )

    # 2. Highest-ranked parsed symbol bodies.
    for sym in graph_rank.ranked_symbols:
        if len(excerpts) >= max_excerpts:
            break
        _try_add(
            sym.path,
            sym.start_line,
            sym.end_line,
            f"ranked_symbol({sym.kind}:{sym.name})",
        )

    # 3. Remaining code files if budget remains (e.g., lexical-fallback repos with 0 AST symbols).
    for ranked_file in graph_rank.ranked_files:
        if len(excerpts) >= max_excerpts:
            break
        parsed_file = parsed_by_path.get(ranked_file.path)
        if parsed_file is None or parsed_file.analysis_mode not in {"tree_sitter", "lexical_fallback"}:
            continue
        lines = lines_by_path.get(ranked_file.path, [])
        if lines:
            _try_add(
                ranked_file.path,
                1,
                min(len(lines), MAX_EXCERPT_LINES),
                f"ranked_file_fallback(rank={ranked_file.rank})",
            )

    return excerpts, provenance


def _map_decision_category(raw_kind: str) -> DecisionCategory:
    """Normalize an MT-05 decision_kind string into a fixed ``DecisionCategory``."""
    lowered = raw_kind.strip().lower()
    if any(tok in lowered for tok in ("entry", "cli", "bootstrap", "startup")):
        return "entry_point"
    if any(tok in lowered for tok in ("storage", "db", "database", "sql", "wal", "persist", "ledger")):
        return "storage_db"
    if any(tok in lowered for tok in ("concurren", "async", "thread", "lock", "mutex", "worker")):
        return "concurrency_async"
    if any(tok in lowered for tok in ("api", "route", "http", "endpoint", "handler", "server")):
        return "api_routes"
    if any(tok in lowered for tok in ("test", "unittest", "assert", "fixture")):
        return "test_infrastructure"
    if "import" in lowered or "dependency" in lowered:
        return "dependency_import"
    if "architecture" in lowered or "pattern" in lowered or "design" in lowered:
        return "architecture_pattern"
    return "other"


def resolve_mt05_max_prompt_tokens(
    max_prompt_tokens: int | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Resolve and validate the per-call MT-05 prompt-token budget."""
    if max_prompt_tokens is not None:
        if isinstance(max_prompt_tokens, bool) or not isinstance(max_prompt_tokens, int):
            raise ValueError("max_prompt_tokens must be an integer")
        if max_prompt_tokens < MIN_MT05_MAX_PROMPT_TOKENS:
            raise ValueError(
                f"max_prompt_tokens must be at least {MIN_MT05_MAX_PROMPT_TOKENS}, got {max_prompt_tokens}"
            )
        return max_prompt_tokens

    values = os.environ if environ is None else environ
    raw = values.get("AUTHENTIQ_MT05_MAX_PROMPT_TOKENS")
    if raw is None:
        return DEFAULT_MT05_MAX_PROMPT_TOKENS
    stripped = raw.strip()
    if re.fullmatch(r"[+-]?\d+", stripped) is None:
        raise ValueError(f"AUTHENTIQ_MT05_MAX_PROMPT_TOKENS must be an integer, got {raw!r}")
    parsed = int(stripped)
    if parsed < MIN_MT05_MAX_PROMPT_TOKENS:
        raise ValueError(
            f"AUTHENTIQ_MT05_MAX_PROMPT_TOKENS must be at least {MIN_MT05_MAX_PROMPT_TOKENS}, got {parsed}"
        )
    return parsed


def _invoke_mt05_batches(
    *,
    repo_name: str,
    excerpts: list[RankedExcerpt],
    provenance: list[RankedExcerptProvenance],
    gateway: LLMGateway | None,
    max_calls: int,
    effective_deadline: float,
    max_prompt_tokens: int | None = None,
) -> tuple[list[DecisionCandidate], list[DecisionCandidate], int, bool, tuple[str, ...]]:
    """Run up to 1--2 bounded MT-05 calls and validate ``excerpt_id`` provenance strictly."""
    if not excerpts or max_calls <= 0:
        return [], [], 0, False, ()

    active_calls = min(MAX_MT05_CALLS_PER_REPO, max(1, max_calls))
    configured_prompt_budget = resolve_mt05_max_prompt_tokens(max_prompt_tokens)
    prov_by_id = {p.excerpt_id: p for p in provenance}
    active_gateway = gateway if gateway is not None else LLMGateway()
    mt05_spec = get_task("MT-05")

    mapped_candidates: list[DecisionCandidate] = []
    rejected_early: list[DecisionCandidate] = []
    calls_made = 0
    fallback_used = False
    error_reasons: list[str] = []

    runtime = active_gateway.runtime
    try:
        active_gateway.initialize()
    except Exception as exc:  # pragma: no cover - let invoke() handle runtime unavailability
        _LOGGER.warning("MT-05 runtime pre-init failed during budgeting for %s: %s", repo_name, exc)
    n_ctx = runtime.n_ctx
    effective_prompt_budget = (
        min(n_ctx - mt05_spec.max_tokens, configured_prompt_budget)
        if n_ctx is not None
        else None
    )

    def _measure_budget(candidate_chunk: list[RankedExcerpt]) -> tuple[bool, int | None]:
        prompt = build_prompt(mt05_spec, MT05Input(excerpts=candidate_chunk))
        if n_ctx is not None:
            tok_count = runtime.count_tokens(prompt)
            if (
                tok_count is None
                or isinstance(tok_count, bool)
                or not isinstance(tok_count, int)
                or tok_count < 0
            ):
                raise ValueError(
                    f"Runtime {runtime.runtime_id!r} enforces n_ctx={n_ctx} but returned invalid token count: {tok_count!r}"
                )
            assert effective_prompt_budget is not None
            return tok_count <= effective_prompt_budget, tok_count
        return len(prompt.user_content) <= MAX_MT05_PROMPT_CHARS_FALLBACK, None

    batches: list[tuple[list[RankedExcerpt], dict[str, RankedExcerptProvenance], int | None]] = []
    current_chunk: list[RankedExcerpt] = []
    current_chunk_tokens: int | None = None
    skipped_oversized_single = 0
    truncated_by_budget = False
    packing_failed_reason: str | None = None

    try:
        for idx, ex in enumerate(excerpts):
            if len(current_chunk) < MAX_EXCERPTS_PER_MT05_CALL:
                fits_next, next_toks = _measure_budget([*current_chunk, ex])
                if fits_next:
                    current_chunk.append(ex)
                    current_chunk_tokens = next_toks
                    continue

            if current_chunk:
                batch_prov = {item.excerpt_id: prov_by_id[item.excerpt_id] for item in current_chunk}
                batches.append((current_chunk, batch_prov, current_chunk_tokens))
                current_chunk = []
                current_chunk_tokens = None
                if len(batches) >= active_calls:
                    truncated_by_budget = True
                    break

            fits_single, single_toks = _measure_budget([ex])
            if fits_single:
                current_chunk = [ex]
                current_chunk_tokens = single_toks
            else:
                skipped_oversized_single += 1
                _LOGGER.warning(
                    "Skipping single oversized MT-05 excerpt %s for %s (exceeds context budget)",
                    ex.excerpt_id,
                    repo_name,
                )

            if idx == len(excerpts) - 1 and current_chunk and len(batches) >= active_calls:
                truncated_by_budget = True
                current_chunk = []
                current_chunk_tokens = None

        if current_chunk and len(batches) < active_calls:
            batch_prov = {item.excerpt_id: prov_by_id[item.excerpt_id] for item in current_chunk}
            batches.append((current_chunk, batch_prov, current_chunk_tokens))
    except Exception as exc:  # noqa: BLE001 - fail closed to deterministic fallback without char bypass
        _LOGGER.warning("MT-05 tokenizer/budget failure for %s: %s", repo_name, exc)
        fallback_used = True
        packing_failed_reason = f"tokenizer_error: {exc}"
        error_reasons.append(packing_failed_reason)
        batches = []
        fallback_chunk = excerpts[:MAX_EXCERPTS_PER_MT05_CALL]
        fallback_prov = {item.excerpt_id: prov_by_id[item.excerpt_id] for item in fallback_chunk}
        fallback_out = mt05_spec.fallback_fn(MT05Input(excerpts=fallback_chunk))
        if isinstance(fallback_out, MT05Output):
            for labeled in fallback_out.decisions:
                prov = fallback_prov.get(labeled.excerpt_id)
                if prov is None:
                    continue
                anchor = CodeAnchor(
                    repo=repo_name,
                    path=prov.path,
                    start_line=prov.start_line,
                    end_line=prov.end_line,
                )
                cat = _map_decision_category(labeled.decision_kind)
                mapped_candidates.append(
                    DecisionCandidate(
                        decision_id=_make_decision_id(
                            repo_name=repo_name,
                            category=cat,
                            decision_kind=labeled.decision_kind,
                            identifier_desc=labeled.identifier_desc,
                            discovery_method="mt05_fallback",
                            anchor=anchor,
                        ),
                        repo_name=repo_name,
                        category=cat,
                        decision_kind=labeled.decision_kind,
                        identifier_desc=labeled.identifier_desc,
                        summary=f"MT-05 fallback ({labeled.decision_kind}) on {prov.path}:{prov.start_line}-{prov.end_line}",
                        discovery_method="mt05_fallback",
                        excerpt_id=labeled.excerpt_id,
                        code_anchor=anchor,
                        verified=False,
                    )
                )

    if skipped_oversized_single > 0:
        error_reasons.append("mt05_single_excerpt_exceeds_budget")
    if truncated_by_budget:
        error_reasons.append("mt05_context_budget_truncated")
        _LOGGER.warning(
            "MT-05 excerpt list for %s truncated to %d batch(es) under context budget",
            repo_name,
            len(batches),
        )

    packed_excerpts_count = sum(len(chunk) for chunk, _, _ in batches)
    truncated_excerpts_count = max(0, len(excerpts) - packed_excerpts_count - skipped_oversized_single)
    _LOGGER.info(
        "MT-05 batch plan: repo=%s configured_budget=%d effective_budget=%s n_ctx=%s "
        "excerpts=%d packed_excerpts=%d batches=%d skipped_oversized=%d truncated_excerpts=%d reasons=%s",
        repo_name,
        configured_prompt_budget,
        effective_prompt_budget,
        n_ctx,
        len(excerpts),
        packed_excerpts_count,
        len(batches),
        skipped_oversized_single,
        truncated_excerpts_count,
        error_reasons or ["none"],
    )

    total_batches = len(batches)
    for batch_idx, (chunk, batch_prov, batch_prompt_tokens) in enumerate(batches, start=1):
        if time.monotonic() >= effective_deadline:
            error_reasons.append("repo_timeout_before_mt05")
            _LOGGER.warning(
                "MT-05 batch skipped: repo=%s batch=%d/%d prompt_tokens=%s timed_out=True reason=repo_timeout_before_mt05",
                repo_name,
                batch_idx,
                total_batches,
                batch_prompt_tokens,
            )
            break
        calls_made += 1
        _LOGGER.info(
            "MT-05 batch start: repo=%s batch=%d/%d excerpts=%d prompt_tokens=%s",
            repo_name,
            batch_idx,
            total_batches,
            len(chunk),
            batch_prompt_tokens,
        )
        mt05_input = MT05Input(excerpts=chunk)
        batch_t0 = time.monotonic()
        batch_timed_out = False
        batch_err: str | None = None
        try:
            response: GatewayResponse = active_gateway.invoke("MT-05", mt05_input)
            fallback_used = fallback_used or response.fallback_used
            if response.error_reason:
                error_reasons.append(response.error_reason)
                batch_err = response.error_reason
                batch_timed_out = "timeout" in response.error_reason.lower()
            output = response.output
            if not isinstance(output, MT05Output):
                raise TypeError(f"Unexpected output type from MT-05: {type(output).__name__}")
        except Exception as exc:  # pragma: no cover - defensive boundary
            _LOGGER.warning("MT-05 gateway invocation error for %s: %s", repo_name, exc)
            fallback_used = True
            batch_err = f"gateway_exception:{exc}"
            error_reasons.append(batch_err)
            output = mt05_spec.fallback_fn(mt05_input)
            if not isinstance(output, MT05Output):  # pragma: no cover
                output = MT05Output(decisions=[])
        batch_duration_ms = round(max(0.0, (time.monotonic() - batch_t0) * 1000.0), 2)
        _LOGGER.info(
            "MT-05 batch done: repo=%s batch=%d/%d duration_ms=%.2f fallback=%s timed_out=%s decisions=%d error_reason=%s",
            repo_name,
            batch_idx,
            total_batches,
            batch_duration_ms,
            fallback_used,
            batch_timed_out,
            len(output.decisions),
            batch_err or "none",
        )

        method: Literal["mt05_model", "mt05_fallback"] = (
            "mt05_fallback" if fallback_used else "mt05_model"
        )
        for labeled in output.decisions:
            prov = batch_prov.get(labeled.excerpt_id)
            if prov is None:
                rejected_early.append(
                    DecisionCandidate(
                        decision_id=_make_decision_id(
                            repo_name=repo_name,
                            category=_map_decision_category(labeled.decision_kind),
                            decision_kind=labeled.decision_kind,
                            identifier_desc=labeled.identifier_desc,
                            discovery_method=method,
                            anchor=None,
                        ),
                        repo_name=repo_name,
                        category=_map_decision_category(labeled.decision_kind),
                        decision_kind=labeled.decision_kind,
                        identifier_desc=labeled.identifier_desc,
                        summary=(
                            f"Rejected MT-05 decision `{labeled.decision_kind}` referencing "
                            f"unknown excerpt_id `{labeled.excerpt_id}`"
                        ),
                        discovery_method=method,
                        excerpt_id=labeled.excerpt_id,
                        code_anchor=None,
                        verified=False,
                        rejection_reason="unknown_or_out_of_batch_excerpt_id",
                    )
                )
                continue

            # Never accept model-supplied paths or line ranges: derive strictly from prov.
            anchor = CodeAnchor(
                repo=repo_name,
                path=prov.path,
                start_line=prov.start_line,
                end_line=prov.end_line,
            )
            cat = _map_decision_category(labeled.decision_kind)
            mapped_candidates.append(
                DecisionCandidate(
                    decision_id=_make_decision_id(
                        repo_name=repo_name,
                        category=cat,
                        decision_kind=labeled.decision_kind,
                        identifier_desc=labeled.identifier_desc,
                        discovery_method=method,
                        anchor=anchor,
                    ),
                    repo_name=repo_name,
                    category=cat,
                    decision_kind=labeled.decision_kind,
                    identifier_desc=labeled.identifier_desc,
                    summary=(
                        f"{labeled.decision_kind}: `{labeled.identifier_desc}` "
                        f"(mapped from excerpt `{prov.excerpt_id}` in `{prov.path}`)"
                    ),
                    discovery_method=method,
                    excerpt_id=prov.excerpt_id,
                    code_anchor=anchor,
                    verified=False,
                )
            )

    return mapped_candidates, rejected_early, calls_made, fallback_used, tuple(error_reasons)


def _deduplicate_candidates(
    candidates: Sequence[DecisionCandidate],
) -> tuple[DecisionCandidate, ...]:
    """Deterministically deduplicate candidates while keeping provenance distinct."""
    dedup: dict[tuple[str, str, str, str, int, int], DecisionCandidate] = {}
    for cand in candidates:
        path = cand.code_anchor.path if cand.code_anchor is not None else ""
        start = cand.code_anchor.start_line if cand.code_anchor is not None else 0
        end = cand.code_anchor.end_line if cand.code_anchor is not None else 0
        key = (
            cand.category,
            cand.decision_kind,
            cand.identifier_desc,
            path,
            start,
            end,
        )
        if key not in dedup:
            dedup[key] = cand
    return tuple(dedup.values())


def _verify_symbols_and_candidates(
    *,
    symbols: Sequence[CodeSymbol],
    candidates: Sequence[DecisionCandidate],
    early_rejected: Sequence[DecisionCandidate],
    validation_context: ValidationContext,
) -> tuple[
    tuple[CodeSymbol, ...],
    int,
    tuple[DecisionCandidate, ...],
    tuple[DecisionCandidate, ...],
]:
    """Verify every ``CodeSymbol`` and ``DecisionCandidate`` via ``state_evidence``."""
    verified_symbols: list[CodeSymbol] = []
    rejected_symbol_count = 0

    for sym in symbols:
        anchor = CodeAnchor(
            repo=sym.repo_name,
            path=sym.path,
            start_line=sym.start_line,
            end_line=sym.end_line,
        )
        res = validate_anchor(anchor, validation_context)
        if res.valid:
            verified_symbols.append(sym)
        else:
            rejected_symbol_count += 1
            _LOGGER.warning(
                "Rejected CodeSymbol %s in %s:%s-%s (%s)",
                sym.name,
                sym.path,
                sym.start_line,
                sym.end_line,
                res.reason,
            )

    deduped = _deduplicate_candidates(candidates)
    verified_decisions: list[DecisionCandidate] = []
    rejected_decisions: list[DecisionCandidate] = list(early_rejected)

    for cand in deduped:
        if cand.code_anchor is None:
            rejected_decisions.append(
                cand.model_copy(
                    update={
                        "verified": False,
                        "rejection_reason": cand.rejection_reason or "missing_code_anchor",
                    }
                )
            )
            continue
        res = validate_anchor(cand.code_anchor, validation_context)
        if res.valid:
            verified_decisions.append(
                cand.model_copy(update={"verified": True, "rejection_reason": None})
            )
        else:
            _LOGGER.warning(
                "Rejected DecisionCandidate %s at %s:%s-%s (%s)",
                cand.decision_kind,
                cand.code_anchor.path,
                cand.code_anchor.start_line,
                cand.code_anchor.end_line,
                res.reason,
            )
            rejected_decisions.append(
                cand.model_copy(
                    update={
                        "verified": False,
                        "rejection_reason": res.reason or "unverified_code_anchor",
                    }
                )
            )

    verified_decisions.sort(
        key=lambda d: (
            d.category,
            d.code_anchor.path if d.code_anchor else "",
            d.code_anchor.start_line if d.code_anchor else 0,
            d.decision_kind,
            d.identifier_desc,
            d.decision_id,
        )
    )
    rejected_decisions.sort(
        key=lambda d: (
            d.category,
            d.code_anchor.path if d.code_anchor else "",
            d.code_anchor.start_line if d.code_anchor else 0,
            d.decision_kind,
            d.identifier_desc,
            d.decision_id,
        )
    )
    return (
        tuple(verified_symbols),
        rejected_symbol_count,
        tuple(verified_decisions),
        tuple(rejected_decisions),
    )


def build_project_profile(
    *,
    git_result: GitInspectionResult,
    build_result: BuildInspectionResult | None = None,
    scan_result: RepoScanResult | None = None,
    parse_result: RepoParseResult | None = None,
    graph_rank: GraphRankResult | None = None,
    gateway: LLMGateway | None = None,
    max_mt05_calls: int = MAX_MT05_CALLS_PER_REPO,
    repo_timeout_seconds: float | None = None,
    deadline_monotonic: float | None = None,
    validation_context: ValidationContext | None = None,
) -> ProjectProfile:
    """Assemble and anchor-verify a ``ProjectProfile`` from T-2.2 and T-2.3 artifacts."""
    started = time.monotonic()
    soft_cap = (
        REPO_SOFT_TIMEOUT_SECONDS
        if repo_timeout_seconds is None
        else max(0.001, float(repo_timeout_seconds))
    )
    effective_deadline = started + soft_cap
    if deadline_monotonic is not None:
        effective_deadline = min(effective_deadline, deadline_monotonic)

    repo_name = git_result.repo_name
    build_facts: BuildFacts = (
        build_result.build_facts if build_result is not None else unknown_build_facts()
    )
    git_facts: GitFacts = git_result.git_facts

    file_count = (
        max(scan_result.total_regular_files_discovered, scan_result.total_selected_files)
        if scan_result is not None
        else 0
    )
    parsed_file_count = (
        (parse_result.tree_sitter_file_count + parse_result.lexical_fallback_file_count)
        if parse_result is not None
        else 0
    )
    parsed_file_count = min(parsed_file_count, file_count)

    languages = dict(scan_result.language_counts) if scan_result is not None else {}

    combined_limits: set[str] = set(git_result.limits_triggered)
    if scan_result is not None:
        combined_limits.update(scan_result.limits_triggered)
    if parse_result is not None:
        combined_limits.update(parse_result.limits_triggered)

    errors: list[str] = []
    if git_result.error_detail:
        errors.append(git_result.error_detail)
    if scan_result is not None:
        errors.extend(scan_result.errors)
    if parse_result is not None:
        for err in parse_result.errors:
            if err not in errors:
                errors.append(err)

    build_discrepancies: tuple[str, ...] = ()
    build_log_status = "missing"
    run_output_status: str | None = None
    if build_result is not None:
        build_log_status = build_result.build_log_status
        run_output_status = build_result.run_output_status
        discrepancies = [
            *(
                [build_result.status_discrepancy]
                if build_result.status_discrepancy
                else []
            ),
            *(w for w in build_result.warnings if w.startswith(("discrepancy:", "run_failed:"))),
        ]
        build_discrepancies = tuple(dict.fromkeys(discrepancies))

    truncated = bool(
        (scan_result is not None and scan_result.truncated)
        or (build_result is not None and (build_result.build_log_truncated or build_result.run_output_truncated))
    )

    det_candidates: tuple[DecisionCandidate, ...] = ()
    mt05_candidates: list[DecisionCandidate] = []
    mt05_early_rejected: list[DecisionCandidate] = []
    mt05_calls_made = 0
    mt05_fallback_used = False
    mt05_error_reasons: tuple[str, ...] = ()
    excerpt_provenance: list[RankedExcerptProvenance] = []

    if (
        git_result.status == "ok"
        and scan_result is not None
        and parse_result is not None
        and graph_rank is not None
    ):
        det_candidates = discover_deterministic_decisions(parse_result, scan_result)
        max_total_excerpts = max(0, min(MAX_MT05_CALLS_PER_REPO, max_mt05_calls)) * MAX_EXCERPTS_PER_MT05_CALL
        excerpts, excerpt_provenance = _build_ranked_excerpts(
            repo_name=repo_name,
            parse_result=parse_result,
            scan_result=scan_result,
            graph_rank=graph_rank,
            max_excerpts=max_total_excerpts,
        )
        if excerpts and max_mt05_calls > 0:
            (
                mt05_candidates,
                mt05_early_rejected,
                mt05_calls_made,
                mt05_fallback_used,
                mt05_error_reasons,
            ) = _invoke_mt05_batches(
                repo_name=repo_name,
                excerpts=excerpts,
                provenance=excerpt_provenance,
                gateway=gateway,
                max_calls=max_mt05_calls,
                effective_deadline=effective_deadline,
            )
            if "repo_timeout_before_mt05" in mt05_error_reasons:
                combined_limits.add("timeout")
                combined_limits.add("limited_analysis")

    if validation_context is not None:
        active_ctx = validation_context
    elif git_result.repo_path:
        active_ctx = ValidationContext(repo_paths={repo_name: git_result.repo_path})
    else:
        active_ctx = ValidationContext(repo_paths={})

    raw_symbols = graph_rank.ranked_symbols if graph_rank is not None else ()
    all_raw_candidates = [*det_candidates, *mt05_candidates]

    (
        verified_symbols,
        rejected_symbol_count,
        verified_decisions,
        rejected_decisions,
    ) = _verify_symbols_and_candidates(
        symbols=raw_symbols,
        candidates=all_raw_candidates,
        early_rejected=mt05_early_rejected,
        validation_context=active_ctx,
    )

    repo_limits = sorted(lim for lim in combined_limits if lim in _ALLOWED_REPOSITORY_LIMITS)
    limited_analysis = bool(
        git_result.status != "ok"
        or (scan_result is not None and scan_result.limited_analysis)
        or (parse_result is not None and parse_result.limited_analysis)
        or "timeout" in combined_limits
        or "limited_analysis" in combined_limits
        or "unsupported_language" in combined_limits
        or "truncated" in combined_limits
    )

    repository_model = Repository(
        repo_name=repo_name,
        file_count=file_count,
        parsed_file_count=parsed_file_count,
        languages=languages,
        limits=repo_limits,  # type: ignore[arg-type]
        git=git_facts,
        build=build_facts,
    )

    rel_index = (
        build_relationship_index(parse_result, validation_context=validation_context)
        if parse_result is not None
        else None
    )
    elapsed = round(max(0.0, time.monotonic() - started), 6)
    return ProjectProfile(
        repo_name=repo_name,
        repository=repository_model,
        symbols=verified_symbols,
        decisions=verified_decisions,
        rejected_candidates=rejected_decisions,
        ranked_files=graph_rank.ranked_files if graph_rank is not None else (),
        excerpt_provenance=tuple(excerpt_provenance),
        deterministic_discovered_count=len(det_candidates),
        mt05_returned_count=len(mt05_candidates) + len(mt05_early_rejected),
        verified_symbol_count=len(verified_symbols),
        rejected_symbol_count=rejected_symbol_count,
        verified_anchor_count=len(verified_decisions),
        rejected_anchor_count=len(rejected_decisions),
        mt05_calls_made=mt05_calls_made,
        mt05_fallback_used=mt05_fallback_used,
        mt05_error_reasons=mt05_error_reasons,
        build_discrepancies=build_discrepancies,
        build_log_status=build_log_status,
        run_output_status=run_output_status,
        truncated=truncated,
        limited_analysis=limited_analysis,
        limits_triggered=tuple(sorted(combined_limits)),
        resolved_relationship_count=(
            rel_index.stats.resolved_count
            if rel_index is not None
            else (len(parse_result.resolved_relationships) if parse_result is not None else 0)
        ),
        unresolved_reference_count=(
            rel_index.stats.unresolved_count
            if rel_index is not None
            else (len(parse_result.references) if parse_result is not None else 0)
        ),
        relationship_index=rel_index,
        errors=tuple(errors),
        elapsed_seconds=elapsed,
    )


def profile_repository(
    repo: RepoInput | tuple[str, str | Path],
    *,
    build_result_entry: BuildResultInput | Mapping[str, Any] | None = None,
    identity: IdentityTokens | None = None,
    caps: H11ResourceCaps | None = None,
    ingest_limits: IngestLimits | None = None,
    gateway: LLMGateway | None = None,
    max_mt05_calls: int = MAX_MT05_CALLS_PER_REPO,
    repo_timeout_seconds: float | None = None,
    deadline_monotonic: float | None = None,
    validation_context: ValidationContext | None = None,
) -> ProjectProfile:
    """End-to-end read-only profiling pipeline for a single repository on ``main``."""
    started = time.monotonic()
    soft_cap = (
        REPO_SOFT_TIMEOUT_SECONDS
        if repo_timeout_seconds is None
        else max(0.001, float(repo_timeout_seconds))
    )
    effective_deadline = started + soft_cap
    if deadline_monotonic is not None:
        effective_deadline = min(effective_deadline, deadline_monotonic)

    if isinstance(repo, RepoInput):
        repo_name = repo.name
        repo_path: str | Path = repo.path
    else:
        repo_name, repo_path = repo

    git_res = inspect_git_repo(repo_name, repo_path, identity=identity)
    known_files = (
        frozenset(entry.path for entry in git_res.tree_entries)
        if git_res.status == "ok"
        else None
    )

    build_res: BuildInspectionResult | None = None
    if build_result_entry is not None:
        build_res = inspect_build_result(
            build_result_entry,
            known_repo_files=known_files,
            limits=ingest_limits,
        )

    scan_res: RepoScanResult | None = None
    parse_res: RepoParseResult | None = None
    rank_res: GraphRankResult | None = None

    if git_res.status == "ok":
        scan_res = scan_repository(
            git_res,
            caps=caps or DEFAULT_H11_CAPS,
            deadline_monotonic=effective_deadline,
        )
        parse_res = parse_repository(
            scan_res,
            repo_timeout_seconds=soft_cap,
            deadline_monotonic=effective_deadline,
        )
        rank_res = rank_repository_graph(parse_res)

    return build_project_profile(
        git_result=git_res,
        build_result=build_res,
        scan_result=scan_res,
        parse_result=parse_res,
        graph_rank=rank_res,
        gateway=gateway,
        max_mt05_calls=max_mt05_calls,
        repo_timeout_seconds=soft_cap,
        deadline_monotonic=effective_deadline,
        validation_context=validation_context,
    )


def profile_repositories(
    repos: Sequence[RepoInput | tuple[str, str | Path]],
    *,
    build_results: Sequence[BuildResultInput | Mapping[str, Any]] | None = None,
    identity: IdentityTokens | None = None,
    caps: H11ResourceCaps | None = None,
    ingest_limits: IngestLimits | None = None,
    gateway: LLMGateway | None = None,
    max_mt05_calls_per_repo: int = MAX_MT05_CALLS_PER_REPO,
    repo_timeout_seconds: float | None = None,
    total_timeout_seconds: float | None = None,
) -> list[ProjectProfile]:
    """Deterministically profile multiple repositories within bounded candidate time."""
    total_cap = (
        TOTAL_REPO_TIMEOUT_SECONDS
        if total_timeout_seconds is None
        else max(0.001, float(total_timeout_seconds))
    )
    deadline = time.monotonic() + total_cap

    build_by_repo: dict[str, BuildResultInput | Mapping[str, Any]] = {}
    for entry in build_results or ():
        if isinstance(entry, BuildResultInput):
            rkey = entry.repo
        elif isinstance(entry, Mapping):
            raw = entry.get("repo")
            rkey = raw.strip() if isinstance(raw, str) and raw.strip() else ""
        else:
            rkey = ""
        if rkey and rkey not in build_by_repo:
            build_by_repo[rkey] = entry

    def _repo_key(item: RepoInput | tuple[str, str | Path]) -> str:
        return item.name if isinstance(item, RepoInput) else item[0]

    ordered = sorted(repos, key=_repo_key)
    return [
        profile_repository(
            item,
            build_result_entry=build_by_repo.get(_repo_key(item)),
            identity=identity,
            caps=caps,
            ingest_limits=ingest_limits,
            gateway=gateway,
            max_mt05_calls=max_mt05_calls_per_repo,
            repo_timeout_seconds=repo_timeout_seconds,
            deadline_monotonic=deadline,
        )
        for item in ordered
    ]


__all__ = [
    "MAX_DETERMINISTIC_CANDIDATES_PER_REPO",
    "MAX_EXCERPT_CHARS",
    "MAX_EXCERPT_LINES",
    "MAX_EXCERPTS_PER_MT05_CALL",
    "MAX_MT05_CALLS_PER_REPO",
    "MAX_RULE_HITS_PER_CATEGORY_PER_FILE",
    "DecisionCandidate",
    "DecisionCategory",
    "ProjectProfile",
    "RankedExcerptProvenance",
    "build_project_profile",
    "discover_deterministic_decisions",
    "profile_repositories",
    "profile_repository",
]
