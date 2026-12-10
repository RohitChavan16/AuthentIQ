"""Deterministic fixed-iteration PageRank file and symbol ranker (``repo_intel.graph_ranker``).

Ranks repository source files and ``CodeSymbol`` definitions using only structural
relationships established by :mod:`ai_interviewer.repo_intel.parser`.

Design guarantees:

* Fixed damping factor (``0.85``), fixed iteration count (``25``), and uniform
  ``1 / N`` initialization — zero randomness.
* Deterministic dangling-node redistribution and stable lexicographical tie-breaking
  by ``path`` (for files) and ``(path, start_line, name, symbol_id)`` (for symbols).
* Never uses file byte length, commit counts, candidate identity, or resume
  claims as ranking weights.
* Ranking is a structural analysis-prioritization signal, not proof of code
  quality, authorship, or candidate contribution.
"""

from __future__ import annotations

from collections import Counter

from pydantic import Field

from ai_interviewer.models import CodeSymbol, NonEmptyText
from ai_interviewer.repo_intel.git_inspector import _RepoIntelModel
from ai_interviewer.repo_intel.parser import RepoParseResult

DEFAULT_DAMPING_FACTOR = 0.85
DEFAULT_PAGERANK_ITERATIONS = 25
_SCORE_ROUND_PRECISION = 10

_ENTRY_POINT_FILENAMES = frozenset(
    {
        "main.py",
        "__main__.py",
        "app.py",
        "server.py",
        "cli.py",
        "index.js",
        "main.js",
        "app.js",
        "server.js",
        "index.ts",
        "main.ts",
        "app.ts",
        "server.ts",
        "main.go",
        "main.rs",
        "lib.rs",
        "main.c",
        "main.cpp",
        "Main.java",
        "App.java",
        "Server.java",
    }
)


class RankedFileScore(_RepoIntelModel):
    """Deterministic structural rank record for one repository file."""

    path: NonEmptyText
    language: NonEmptyText
    score: float = Field(ge=0.0)
    rank: int = Field(ge=1)
    in_degree: int = Field(default=0, ge=0)
    out_degree: int = Field(default=0, ge=0)
    definition_count: int = Field(default=0, ge=0)
    is_entry_point: bool = False
    limited_analysis: bool = False


class GraphRankResult(_RepoIntelModel):
    """Complete deterministic file and symbol ranking for a parsed repository."""

    repo_name: NonEmptyText
    algorithm: NonEmptyText = "fixed_iteration_pagerank"
    damping_factor: float = Field(default=DEFAULT_DAMPING_FACTOR, gt=0.0, lt=1.0)
    iterations: int = Field(default=DEFAULT_PAGERANK_ITERATIONS, ge=1)
    node_count: int = Field(default=0, ge=0)
    edge_count: int = Field(default=0, ge=0)
    ranked_files: tuple[RankedFileScore, ...] = ()
    ranked_symbols: tuple[CodeSymbol, ...] = ()
    note: NonEmptyText = (
        "Prioritization signal from structural import/reference graph only; "
        "not proof of candidate contribution or code quality."
    )


def _detect_entry_point(path: str, definitions: tuple[CodeSymbol, ...]) -> bool:
    """Detect reliable structural entry-point indicators from path or ``main`` def."""
    basename = path.rsplit("/", 1)[-1]
    if basename in _ENTRY_POINT_FILENAMES:
        return True
    for sym in definitions:
        leaf = sym.name.rsplit(".", 1)[-1]
        if leaf == "main" and sym.kind in {"function", "method"}:
            return True
    return False


def rank_repository_graph(
    parse_result: RepoParseResult,
    *,
    damping_factor: float = DEFAULT_DAMPING_FACTOR,
    iterations: int = DEFAULT_PAGERANK_ITERATIONS,
    include_non_code: bool = False,
) -> GraphRankResult:
    """Compute fixed-iteration PageRank scores over *parse_result*.

    Inputs are canonicalized and sorted prior to matrix construction so that
    any permutation of input file records or relationship lists produces identical
    scores and tie-broken ordering.
    """
    if not (0.0 < damping_factor < 1.0):
        raise ValueError("damping_factor must be strictly between 0.0 and 1.0")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    eligible_files = [
        f
        for f in parse_result.files
        if include_non_code or f.analysis_mode not in {"non_code_skipped"}
    ]
    # Deduplicate and sort lexicographically by path for permutation invariance.
    by_path = {f.path: f for f in sorted(eligible_files, key=lambda item: item.path)}
    nodes = sorted(by_path.keys())
    n = len(nodes)

    if n == 0:
        return GraphRankResult(
            repo_name=parse_result.repo_name,
            damping_factor=damping_factor,
            iterations=iterations,
            node_count=0,
            edge_count=0,
            ranked_files=(),
            ranked_symbols=(),
        )

    node_index = {path: idx for idx, path in enumerate(nodes)}
    # Aggregate directed edge weights deterministically over (source, target).
    edge_weights: dict[tuple[str, str], float] = {}
    imported_ref_counts: Counter[tuple[str, str]] = Counter()

    for rel in sorted(
        parse_result.resolved_relationships,
        key=lambda r: (r.source_path, r.target_path, r.relationship_kind, r.symbol_name or "", r.line),
    ):
        if rel.source_path not in node_index or rel.target_path not in node_index:
            continue
        if rel.source_path == rel.target_path:
            continue
        pair = (rel.source_path, rel.target_path)
        if rel.relationship_kind == "import_file":
            edge_weights[pair] = max(edge_weights.get(pair, 0.0), 1.0)
        elif rel.relationship_kind == "imported_symbol_reference":
            edge_weights[pair] = edge_weights.get(pair, 1.0) + 0.5
            if rel.symbol_name:
                imported_ref_counts[(rel.target_path, rel.symbol_name)] += 1

    outgoing: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    out_weight_sums = [0.0 for _ in range(n)]
    in_degree = [0 for _ in range(n)]
    out_degree = [0 for _ in range(n)]

    for src, dst in sorted(edge_weights.keys()):
        weight = edge_weights[(src, dst)]
        s_idx = node_index[src]
        d_idx = node_index[dst]
        outgoing[s_idx].append((d_idx, weight))
        out_weight_sums[s_idx] += weight
        out_degree[s_idx] += 1
        in_degree[d_idx] += 1

    scores = [1.0 / n for _ in range(n)]
    teleport = (1.0 - damping_factor) / n

    for _ in range(iterations):
        dangling_mass = sum(scores[i] for i in range(n) if out_weight_sums[i] == 0.0)
        base_mass = teleport + damping_factor * (dangling_mass / n)
        next_scores = [base_mass for _ in range(n)]
        for s_idx in range(n):
            total_w = out_weight_sums[s_idx]
            if total_w <= 0.0:
                continue
            share_base = damping_factor * scores[s_idx] / total_w
            for d_idx, w in outgoing[s_idx]:
                next_scores[d_idx] += share_base * w
        scores = next_scores

    rounded_scores = [round(max(0.0, s), _SCORE_ROUND_PRECISION) for s in scores]
    file_score_map = {nodes[i]: rounded_scores[i] for i in range(n)}

    ordered_indices = sorted(
        range(n),
        key=lambda i: (-rounded_scores[i], nodes[i]),
    )
    ranked_files = tuple(
        RankedFileScore(
            path=nodes[idx],
            language=by_path[nodes[idx]].language,
            score=rounded_scores[idx],
            rank=rank_pos,
            in_degree=in_degree[idx],
            out_degree=out_degree[idx],
            definition_count=len(by_path[nodes[idx]].definitions),
            is_entry_point=_detect_entry_point(nodes[idx], by_path[nodes[idx]].definitions),
            limited_analysis=by_path[nodes[idx]].limited_analysis,
        )
        for rank_pos, idx in enumerate(ordered_indices, start=1)
    )

    updated_symbols: list[CodeSymbol] = []
    for sym in parse_result.definitions:
        f_score = file_score_map.get(sym.path, 0.0)
        leaf_name = sym.name.rsplit(".", 1)[-1]
        ref_hits = max(
            imported_ref_counts.get((sym.path, sym.name), 0),
            imported_ref_counts.get((sym.path, leaf_name), 0),
        )
        sym_score = round(f_score * (1.0 + 0.1 * min(ref_hits, 5)), _SCORE_ROUND_PRECISION)
        updated_symbols.append(sym.model_copy(update={"rank_score": max(0.0, sym_score)}))

    updated_symbols.sort(
        key=lambda sym: (-sym.rank_score, sym.path, sym.start_line, sym.name, sym.symbol_id)
    )

    return GraphRankResult(
        repo_name=parse_result.repo_name,
        damping_factor=damping_factor,
        iterations=iterations,
        node_count=n,
        edge_count=len(edge_weights),
        ranked_files=ranked_files,
        ranked_symbols=tuple(updated_symbols),
    )


__all__ = [
    "DEFAULT_DAMPING_FACTOR",
    "DEFAULT_PAGERANK_ITERATIONS",
    "GraphRankResult",
    "RankedFileScore",
    "rank_repository_graph",
]
