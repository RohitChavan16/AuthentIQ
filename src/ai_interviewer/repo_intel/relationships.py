"""Lightweight symbol-level repository relationship model and deterministic index.

Extracts and resolves concrete code relationships from Tree-sitter parse results
without modifying PageRank file/symbol importance scoring.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ai_interviewer.models import CodeAnchor, CodeSymbol, NonEmptyText
from ai_interviewer.repo_intel.git_inspector import _RepoIntelModel
from ai_interviewer.repo_intel.parser import ImportSpec, ParsedFileResult, RepoParseResult
from ai_interviewer.state_evidence.validators import ValidationContext, validate_anchor
from ai_interviewer.utils.hashing import content_hash_id

SymbolRelationshipType = Literal[
    "direct_function_call",
    "method_call",
    "constructor_instantiation",
    "import_dependency",
    "inheritance",
]

ResolutionStatus = Literal["resolved", "unresolved", "ambiguous", "external"]

_INTERACTION_TYPES = frozenset(
    {
        "direct_function_call",
        "method_call",
        "constructor_instantiation",
        "inheritance",
    }
)


class SymbolRelationship(_RepoIntelModel):
    """Concrete, snapshot-scoped repository relationship between code entities."""

    relationship_id: NonEmptyText
    repo_name: NonEmptyText
    source_symbol_id: NonEmptyText | None = None
    target_symbol_id: NonEmptyText | None = None
    source_symbol_name: str | None = None
    target_symbol_name: NonEmptyText
    source_path: NonEmptyText
    target_path: NonEmptyText | None = None
    relationship_type: SymbolRelationshipType
    resolution_status: ResolutionStatus
    line: int = Field(ge=1)
    anchor: CodeAnchor
    target_anchor: CodeAnchor | None = None
    limitation: str | None = None


class RelationshipIndexStats(_RepoIntelModel):
    """Deterministic extraction and resolution counters."""

    parsed_file_count: int = Field(default=0, ge=0)
    symbol_count: int = Field(default=0, ge=0)
    candidate_count: int = Field(default=0, ge=0)
    resolved_count: int = Field(default=0, ge=0)
    unresolved_count: int = Field(default=0, ge=0)
    ambiguous_count: int = Field(default=0, ge=0)
    rejected_count: int = Field(default=0, ge=0)


class RelationshipIndex(_RepoIntelModel):
    """Deterministic, deduplicated repository relationship index."""

    repo_name: NonEmptyText
    relationships: tuple[SymbolRelationship, ...] = ()
    stats: RelationshipIndexStats = Field(default_factory=RelationshipIndexStats)

    def resolved_interactions(self) -> tuple[SymbolRelationship, ...]:
        """Return resolved symbol-to-symbol interactions (excluding file-only imports)."""
        return tuple(
            rel
            for rel in self.relationships
            if rel.resolution_status == "resolved"
            and rel.relationship_type in _INTERACTION_TYPES
            and rel.source_symbol_id is not None
            and rel.target_symbol_id is not None
        )


def _enclosing_symbol(parsed_file: ParsedFileResult, line: int) -> CodeSymbol | None:
    """Return the innermost callable/container ``CodeSymbol`` covering *line*."""
    covering = [
        sym
        for sym in parsed_file.definitions
        if sym.start_line <= line <= sym.end_line
    ]
    if not covering:
        return None
    callable_kinds = {"function", "method", "constructor"}
    callables = [s for s in covering if s.kind in callable_kinds]
    pool = callables if callables else covering
    pool.sort(key=lambda s: (s.end_line - s.start_line, s.start_line, s.symbol_id))
    return pool[0]


def _make_rel_id(
    *,
    repo_name: str,
    source_path: str,
    source_symbol_id: str | None,
    target_path: str | None,
    target_symbol_id: str | None,
    target_symbol_name: str,
    relationship_type: str,
    line: int,
) -> str:
    return "rel_" + content_hash_id(
        {
            "repo": repo_name,
            "source_path": source_path,
            "source_symbol_id": source_symbol_id,
            "target_path": target_path,
            "target_symbol_id": target_symbol_id,
            "target_symbol_name": target_symbol_name,
            "relationship_type": relationship_type,
            "line": line,
        }
    )


def build_relationship_index(
    parse_result: RepoParseResult,
    *,
    validation_context: ValidationContext | None = None,
) -> RelationshipIndex:
    """Build a deterministic ``RelationshipIndex`` from *parse_result*."""
    repo_name = parse_result.repo_name
    by_path: dict[str, ParsedFileResult] = {f.path: f for f in parse_result.files}

    # Indexed symbol lookup: (path, leaf_or_qualified_name) -> list[CodeSymbol]
    symbols_by_file_name: dict[tuple[str, str], list[CodeSymbol]] = {}
    all_symbols_count = 0
    for f in parse_result.files:
        for sym in f.definitions:
            all_symbols_count += 1
            symbols_by_file_name.setdefault((f.path, sym.name), []).append(sym)
            if "." in sym.name:
                leaf = sym.name.rsplit(".", 1)[-1]
                symbols_by_file_name.setdefault((f.path, leaf), []).append(sym)

    # Map import_file edges from parser's resolved_relationships
    imported_targets_by_file: dict[str, set[str]] = {}
    import_specs_by_file: dict[str, list[ImportSpec]] = {
        f.path: list(f.imports) for f in parse_result.files
    }

    relationships: list[SymbolRelationship] = []
    candidate_count = 0
    rejected_count = 0

    def _validate_anchors(anc: CodeAnchor, target_anc: CodeAnchor | None) -> bool:
        if validation_context is None:
            return True
        if not validate_anchor(anc, validation_context, in_brief=False).valid:
            return False
        if target_anc is not None and not validate_anchor(target_anc, validation_context, in_brief=False).valid:
            return False
        return True

    # 1. File-level import dependencies (kept strictly as 'import_dependency')
    for rel in parse_result.resolved_relationships:
        if rel.relationship_kind != "import_file":
            continue
        imported_targets_by_file.setdefault(rel.source_path, set()).add(rel.target_path)
        candidate_count += 1
        anc = CodeAnchor(repo=repo_name, path=rel.source_path, start_line=rel.line, end_line=rel.line)
        if not _validate_anchors(anc, None):
            rejected_count += 1
            continue
        relationships.append(
            SymbolRelationship(
                relationship_id=_make_rel_id(
                    repo_name=repo_name,
                    source_path=rel.source_path,
                    source_symbol_id=None,
                    target_path=rel.target_path,
                    target_symbol_id=None,
                    target_symbol_name=rel.target_path,
                    relationship_type="import_dependency",
                    line=rel.line,
                ),
                repo_name=repo_name,
                source_symbol_id=None,
                target_symbol_id=None,
                source_symbol_name=None,
                target_symbol_name=rel.target_path,
                source_path=rel.source_path,
                target_path=rel.target_path,
                relationship_type="import_dependency",
                resolution_status="resolved",
                line=rel.line,
                anchor=anc,
                target_anchor=None,
                limitation="module_import_only",
            )
        )

    # 2. Symbol-level call, instantiation, method call, and inheritance references
    for f in sorted(parse_result.files, key=lambda item: item.path):
        imported_targets = sorted(imported_targets_by_file.get(f.path, ()))
        file_imports = import_specs_by_file.get(f.path, [])

        for ref in f.references:
            if ref.source != "tree_sitter":
                continue
            candidate_count += 1
            anc = CodeAnchor(repo=repo_name, path=f.path, start_line=ref.line, end_line=ref.line)
            if not _validate_anchors(anc, None):
                rejected_count += 1
                continue

            caller = _enclosing_symbol(f, ref.line)
            src_id = caller.symbol_id if caller is not None else None
            src_name = caller.name if caller is not None else None

            if ref.reference_kind == "inheritance":
                rel_type: SymbolRelationshipType = "inheritance"
            elif ref.reference_kind == "instantiation":
                rel_type = "constructor_instantiation"
            elif ref.receiver in ("self", "this"):
                rel_type = "method_call"
            else:
                rel_type = "direct_function_call"

            target_sym: CodeSymbol | None = None
            status: ResolutionStatus = "unresolved"
            limitation: str | None = None

            # Case E: self/this method call within known container class
            if ref.receiver in ("self", "this"):
                if ref.container_name:
                    matches = symbols_by_file_name.get((f.path, f"{ref.container_name}.{ref.name}"), [])
                    if len(matches) == 1:
                        target_sym = matches[0]
                        status = "resolved"
                    elif len(matches) > 1:
                        status = "ambiguous"
                        limitation = "ambiguous_method_in_class"
                    else:
                        status = "unresolved"
                        limitation = "method_not_defined_on_class"
                else:
                    status = "unresolved"
                    limitation = "missing_class_scope"

            # Case C / Receiver calls: e.g. requests.get(...) or module_alias.fn(...)
            elif ref.receiver is not None:
                # Check if receiver matches an imported module basename in this file
                module_matches: list[CodeSymbol] = []
                for tgt_path in imported_targets:
                    stem = tgt_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                    if stem == ref.receiver:
                        module_matches.extend(symbols_by_file_name.get((tgt_path, ref.name), []))
                if len(module_matches) == 1:
                    target_sym = module_matches[0]
                    status = "resolved"
                    if target_sym.kind == "class":
                        rel_type = "constructor_instantiation"
                elif len(module_matches) > 1:
                    status = "ambiguous"
                    limitation = "ambiguous_module_member"
                else:
                    # External library or dynamic object dispatch
                    is_external_mod = any(
                        imp.module.split(".")[0] == ref.receiver
                        for imp in file_imports
                    )
                    status = "external" if is_external_mod else "unresolved"
                    limitation = (
                        "external_library_call"
                        if is_external_mod
                        else "dynamic_or_unqualified_receiver"
                    )

            # Case A & B & D: Bare call / instantiation / inheritance
            else:
                local_matches = symbols_by_file_name.get((f.path, ref.name), [])
                if len(local_matches) == 1:
                    target_sym = local_matches[0]
                    status = "resolved"
                    if target_sym.kind == "class" and rel_type == "direct_function_call":
                        rel_type = "constructor_instantiation"
                elif len(local_matches) > 1:
                    status = "ambiguous"
                    limitation = "ambiguous_same_file_symbol"
                else:
                    cross_matches: list[CodeSymbol] = []
                    for tgt_path in imported_targets:
                        cross_matches.extend(symbols_by_file_name.get((tgt_path, ref.name), []))
                    if len(cross_matches) == 1:
                        target_sym = cross_matches[0]
                        status = "resolved"
                        if target_sym.kind == "class" and rel_type == "direct_function_call":
                            rel_type = "constructor_instantiation"
                    elif len(cross_matches) > 1:
                        status = "ambiguous"
                        limitation = "ambiguous_imported_symbol"
                    else:
                        status = "external" if not imported_targets else "unresolved"
                        limitation = "external_or_unresolvable_symbol"

            target_anc: CodeAnchor | None = None
            if target_sym is not None:
                target_anc = CodeAnchor(
                    repo=repo_name,
                    path=target_sym.path,
                    start_line=target_sym.start_line,
                    end_line=target_sym.end_line,
                )
                if not _validate_anchors(anc, target_anc):
                    rejected_count += 1
                    continue

            if status == "resolved" and src_id is None:
                # Top-level call outside any symbol cannot form a symbol-to-symbol edge
                status = "unresolved"
                limitation = "no_enclosing_caller_symbol"

            relationships.append(
                SymbolRelationship(
                    relationship_id=_make_rel_id(
                        repo_name=repo_name,
                        source_path=f.path,
                        source_symbol_id=src_id,
                        target_path=target_sym.path if target_sym is not None else None,
                        target_symbol_id=target_sym.symbol_id if target_sym is not None else None,
                        target_symbol_name=target_sym.name if target_sym is not None else ref.name,
                        relationship_type=rel_type,
                        line=ref.line,
                    ),
                    repo_name=repo_name,
                    source_symbol_id=src_id,
                    target_symbol_id=target_sym.symbol_id if target_sym is not None else None,
                    source_symbol_name=src_name,
                    target_symbol_name=target_sym.name if target_sym is not None else ref.name,
                    source_path=f.path,
                    target_path=target_sym.path if target_sym is not None else None,
                    relationship_type=rel_type,
                    resolution_status=status,
                    line=ref.line,
                    anchor=anc,
                    target_anchor=target_anc,
                    limitation=limitation,
                )
            )

    dedup: dict[str, SymbolRelationship] = {}
    for item in relationships:
        if item.relationship_id not in dedup:
            dedup[item.relationship_id] = item

    ordered = tuple(
        dedup[k]
        for k in sorted(
            dedup,
            key=lambda rid: (
                dedup[rid].source_path,
                dedup[rid].line,
                dedup[rid].relationship_type,
                dedup[rid].target_symbol_name,
                rid,
            ),
        )
    )

    stats = RelationshipIndexStats(
        parsed_file_count=len(parse_result.files),
        symbol_count=all_symbols_count,
        candidate_count=candidate_count,
        resolved_count=sum(1 for r in ordered if r.resolution_status == "resolved"),
        unresolved_count=sum(1 for r in ordered if r.resolution_status in ("unresolved", "external")),
        ambiguous_count=sum(1 for r in ordered if r.resolution_status == "ambiguous"),
        rejected_count=rejected_count,
    )
    return RelationshipIndex(repo_name=repo_name, relationships=ordered, stats=stats)


__all__ = [
    "RelationshipIndex",
    "RelationshipIndexStats",
    "ResolutionStatus",
    "SymbolRelationship",
    "SymbolRelationshipType",
    "build_relationship_index",
]
