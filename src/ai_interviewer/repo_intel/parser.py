"""Deterministic Tree-sitter repository parser and bounded lexical fallback (``repo_intel.parser``).

Parses source files selected from committed Git ``main`` blobs via
:mod:`ai_interviewer.repo_intel.scanner`. Enforces D-008 semantic boundaries:

* Syntax definitions (``CodeSymbol``), imports (``ImportSpec``), and syntactic
  call/instantiation references (``SymbolReference``) are kept distinct.
* Syntactic call expressions are never recorded as resolved relationships unless
  an intra-repo import/include link to the target file exists.
* Unsupported code languages and failed AST parses use a bounded lexical
  fallback marked ``limited_analysis=True`` without fabricating definitions.
"""

from __future__ import annotations

import logging
import posixpath
import re
import sys
import time
from collections import Counter
from typing import Literal

from pydantic import Field
from tree_sitter import Node, Parser as TSParser
from tree_sitter_language_pack import get_parser

from ai_interviewer.models import CodeSymbol, NonEmptyText
from ai_interviewer.repo_intel.git_inspector import _RepoIntelModel
from ai_interviewer.repo_intel.scanner import (
    REPO_SOFT_TIMEOUT_SECONDS,
    TOTAL_REPO_TIMEOUT_SECONDS,
    RepoScanResult,
    ScannedFile,
)
from ai_interviewer.utils.hashing import content_hash_id

_LOGGER = logging.getLogger("ai_interviewer.repo_intel.parser")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    _LOGGER.addHandler(_handler)
    _LOGGER.propagate = False

TREE_SITTER_SUPPORTED_LANGUAGES = frozenset(
    {
        "javascript",
        "typescript",
        "tsx",
        "python",
        "java",
        "c",
        "cpp",
        "go",
        "rust",
    }
)

NON_CODE_LANGUAGES = frozenset(
    {
        "markdown",
        "json",
        "toml",
        "yaml",
        "xml",
        "text",
    }
)

MAX_AST_NODES_PER_FILE = 250_000
MAX_SYNTAX_ERROR_LINES_RECORDED = 20
MAX_LEXICAL_TOKENS_PER_FILE = 200
LEXICAL_FALLBACK_SOURCE = "bounded regex identifier scan (limited_analysis=True)"

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,63}\b")
_LEXICAL_STOPWORDS = frozenset(
    {
        "and",
        "any",
        "are",
        "arg",
        "args",
        "begin",
        "bool",
        "boolean",
        "break",
        "case",
        "catch",
        "char",
        "class",
        "const",
        "continue",
        "def",
        "default",
        "define",
        "delete",
        "div",
        "done",
        "double",
        "elif",
        "else",
        "end",
        "endif",
        "enum",
        "export",
        "extends",
        "false",
        "finally",
        "float",
        "for",
        "from",
        "fun",
        "func",
        "function",
        "global",
        "html",
        "http",
        "https",
        "import",
        "include",
        "int",
        "interface",
        "into",
        "let",
        "local",
        "long",
        "null",
        "none",
        "not",
        "or",
        "package",
        "private",
        "protected",
        "public",
        "return",
        "select",
        "self",
        "set",
        "static",
        "str",
        "string",
        "struct",
        "super",
        "switch",
        "then",
        "this",
        "throw",
        "true",
        "try",
        "type",
        "typedef",
        "unsigned",
        "use",
        "using",
        "var",
        "void",
        "where",
        "while",
        "with",
    }
)

AnalysisMode = Literal["tree_sitter", "lexical_fallback", "non_code_skipped", "timeout_skipped"]

_PARSER_CACHE: dict[str, TSParser] = {}


class ImportSpec(_RepoIntelModel):
    """Syntactic import or include extracted from Tree-sitter AST."""

    path: NonEmptyText
    language: NonEmptyText
    module: NonEmptyText
    imported_names: tuple[str, ...] = ()
    is_relative: bool = False
    line: int = Field(ge=1)
    source: Literal["tree_sitter"] = "tree_sitter"


class SymbolReference(_RepoIntelModel):
    """Unresolved syntactic reference, call expression, or lexical occurrence."""

    path: NonEmptyText
    name: NonEmptyText
    reference_kind: Literal["call", "instantiation", "macro_invocation", "lexical_identifier", "inheritance"]
    line: int = Field(ge=1)
    source: Literal["tree_sitter", "lexical_fallback"]
    resolved: Literal[False] = False
    receiver: str | None = None
    container_name: str | None = None


class LexicalToken(_RepoIntelModel):
    """Bounded identifier token extracted via fallback when AST parsing is unavailable."""

    path: NonEmptyText
    identifier: NonEmptyText
    line: int = Field(ge=1)
    occurrences: int = Field(ge=1)
    source: Literal["lexical_fallback"] = "lexical_fallback"


class ResolvedRelationship(_RepoIntelModel):
    """Intra-repository relationship established via concrete import/include resolution."""

    source_path: NonEmptyText
    target_path: NonEmptyText
    relationship_kind: Literal["import_file", "imported_symbol_reference"]
    symbol_name: str | None = None
    line: int = Field(ge=1)
    evidence: NonEmptyText


class ParsedFileResult(_RepoIntelModel):
    """Structured parse output for one file selected by ``repo_intel.scanner``."""

    path: NonEmptyText
    language: NonEmptyText
    analysis_mode: AnalysisMode
    size_bytes: int = Field(ge=0)
    line_count: int = Field(ge=0)
    is_empty: bool = False
    invalid_utf8: bool = False
    limited_analysis: bool = False
    fallback_reason: str | None = None
    has_syntax_errors: bool = False
    syntax_error_count: int = Field(default=0, ge=0)
    syntax_error_lines: tuple[int, ...] = ()
    ast_node_limit_reached: bool = False
    definitions: tuple[CodeSymbol, ...] = ()
    imports: tuple[ImportSpec, ...] = ()
    references: tuple[SymbolReference, ...] = ()
    lexical_tokens: tuple[LexicalToken, ...] = ()
    errors: tuple[str, ...] = ()


class RepoParseResult(_RepoIntelModel):
    """Aggregated deterministic structural parse result for a single repository."""

    repo_name: NonEmptyText
    files: tuple[ParsedFileResult, ...] = ()
    definitions: tuple[CodeSymbol, ...] = ()
    imports: tuple[ImportSpec, ...] = ()
    references: tuple[SymbolReference, ...] = ()
    lexical_tokens: tuple[LexicalToken, ...] = ()
    resolved_relationships: tuple[ResolvedRelationship, ...] = ()
    tree_sitter_file_count: int = Field(default=0, ge=0)
    lexical_fallback_file_count: int = Field(default=0, ge=0)
    non_code_skipped_count: int = Field(default=0, ge=0)
    timeout_skipped_count: int = Field(default=0, ge=0)
    syntax_error_file_count: int = Field(default=0, ge=0)
    total_syntax_errors: int = Field(default=0, ge=0)
    language_coverage: dict[str, int] = Field(default_factory=dict)
    limited_analysis: bool = False
    limits_triggered: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    elapsed_seconds: float = Field(default=0.0, ge=0.0)


def _get_ts_parser(language: str) -> TSParser:
    """Return a cached Tree-sitter parser for a supported *language*."""
    cached = _PARSER_CACHE.get(language)
    if cached is not None:
        return cached
    parser = get_parser(language)  # type: ignore[arg-type]
    _PARSER_CACHE[language] = parser
    return parser


def _decode_source_bytes(raw: bytes) -> tuple[str, bytes, int, bool]:
    """Decode *raw* bytes safely with UTF-8 replacement and compute line count."""
    if not raw:
        return "", b"", 0, False
    invalid_utf8 = False
    try:
        text = raw.decode("utf-8", errors="strict")
        safe_bytes = raw
    except UnicodeDecodeError:
        invalid_utf8 = True
        text = raw.decode("utf-8", errors="replace")
        safe_bytes = text.encode("utf-8")
    line_count = len(safe_bytes.split(b"\n"))
    return text, safe_bytes, line_count, invalid_utf8


def _node_line_range(node: Node, line_count: int) -> tuple[int, int]:
    """Convert Tree-sitter 0-based points into valid 1-based inclusive line bounds."""
    if line_count <= 0:
        return 1, 1
    start_row, _ = node.start_point
    end_row, end_col = node.end_point
    start_line = start_row + 1
    end_line = end_row if (end_col == 0 and end_row > start_row) else end_row + 1
    start_line = max(1, min(start_line, line_count))
    end_line = max(start_line, min(end_line, line_count))
    return start_line, end_line


def _node_text(node: Node | None) -> str:
    """Decode UTF-8 text of *node*, returning stripped empty-safe text."""
    if node is None or node.text is None:
        return ""
    return node.text.decode("utf-8", errors="replace").strip()


def _strip_quotes(value: str) -> str:
    """Remove outer string quotes or C angle brackets cleanly."""
    cleaned = value.strip()
    if len(cleaned) >= 2:
        if (cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"', "`"}) or (
            cleaned[0] == "<" and cleaned[-1] == ">"
        ):
            return cleaned[1:-1].strip()
    return cleaned


def _leaf_identifier(node: Node | None) -> str:
    """Extract the right-most concise identifier from a call target AST subtree."""
    if node is None:
        return ""
    target = node
    # Unwrap common call/attribute chains deterministically with bounded steps.
    for _ in range(16):
        ntype = target.type
        if ntype in {
            "identifier",
            "property_identifier",
            "field_identifier",
            "type_identifier",
            "namespace_identifier",
            "destructor_name",
        }:
            return _node_text(target)
        if ntype == "attribute":
            attr = target.child_by_field_name("attribute")
            if attr is not None:
                target = attr
                continue
        if ntype == "member_expression":
            prop = target.child_by_field_name("property")
            if prop is not None:
                target = prop
                continue
        if ntype in {"field_expression", "selector_expression"}:
            field = target.child_by_field_name("field")
            if field is not None:
                target = field
                continue
        if ntype == "scoped_identifier":
            name_node = target.child_by_field_name("name")
            if name_node is not None:
                target = name_node
                continue
        if ntype == "qualified_identifier":
            name_node = target.child_by_field_name("name")
            if name_node is not None:
                target = name_node
                continue
        if ntype == "generic_function":
            fn_node = target.child_by_field_name("function")
            if fn_node is not None:
                target = fn_node
                continue
        if ntype == "macro_invocation":
            macro_node = target.child_by_field_name("macro")
            if macro_node is not None:
                target = macro_node
                continue
        break
    raw = _node_text(target)
    if not raw or len(raw) > 80:
        return ""
    if " " in raw or "\n" in raw:
        return ""
    return raw


def _c_declarator_name(declarator: Node | None) -> str:
    """Extract function/type identifier iteratively from C/C++ declarator trees."""
    current = declarator
    for _ in range(24):
        if current is None:
            return ""
        if current.type in {
            "identifier",
            "field_identifier",
            "type_identifier",
            "destructor_name",
            "operator_name",
        }:
            return _node_text(current)
        if current.type in {"qualified_identifier", "scoped_identifier"}:
            name_node = current.child_by_field_name("name")
            return _c_declarator_name(name_node) if name_node is not None else _node_text(current)
        inner = current.child_by_field_name("declarator")
        if inner is not None:
            current = inner
            continue
        # Fallback: inspect first meaningful child if structured field absent.
        next_child: Node | None = None
        for child in current.children:
            if child.type in {
                "function_declarator",
                "pointer_declarator",
                "reference_declarator",
                "parenthesized_declarator",
                "array_declarator",
                "qualified_identifier",
                "identifier",
                "field_identifier",
                "type_identifier",
                "destructor_name",
                "operator_name",
            }:
                next_child = child
                break
        if next_child is None:
            return ""
        current = next_child
    return ""


def _make_code_symbol(
    *,
    repo_name: str,
    path: str,
    name: str,
    kind: str,
    start_line: int,
    end_line: int,
    snippet_text: str,
) -> CodeSymbol:
    """Build a deterministic ``CodeSymbol`` anchored to exact file line bounds."""
    content_hash = content_hash_id({"snippet": snippet_text})
    symbol_id = content_hash_id(
        {
            "repo_name": repo_name,
            "path": path,
            "kind": kind,
            "name": name,
            "start_line": start_line,
            "end_line": end_line,
            "content_hash": content_hash,
        }
    )
    return CodeSymbol(
        symbol_id=symbol_id,
        repo_name=repo_name,
        path=path,
        name=name,
        kind=kind,
        start_line=start_line,
        end_line=end_line,
        content_hash=content_hash,
        rank_score=0.0,
    )


def _extract_python_import(node: Node, path: str, line_count: int) -> list[ImportSpec]:
    """Extract Python ``import`` and ``from ... import ...`` declarations."""
    line, _ = _node_line_range(node, line_count)
    specs: list[ImportSpec] = []
    if node.type == "import_statement":
        for child in node.named_children:
            module_name = ""
            if child.type == "dotted_name":
                module_name = _node_text(child)
            elif child.type == "aliased_import":
                name_node = child.child_by_field_name("name")
                module_name = _node_text(name_node)
            if module_name:
                specs.append(
                    ImportSpec(
                        path=path,
                        language="python",
                        module=module_name,
                        imported_names=(),
                        is_relative=False,
                        line=line,
                    )
                )
        return specs

    if node.type == "import_from_statement":
        module_name = ""
        is_relative = False
        imported_names: list[str] = []
        mod_node = node.child_by_field_name("module_name")
        if mod_node is not None:
            if mod_node.type == "relative_import":
                is_relative = True
                module_name = _node_text(mod_node)
            else:
                module_name = _node_text(mod_node)
        seen_import_kw = False
        for child in node.children:
            if child.type == "import":
                seen_import_kw = True
                continue
            if not seen_import_kw:
                if child.type == "relative_import" and not module_name:
                    is_relative = True
                    module_name = _node_text(child)
                continue
            if child.type == "dotted_name":
                imported_names.append(_node_text(child))
            elif child.type == "aliased_import":
                alias_target = child.child_by_field_name("name")
                if alias_target is not None:
                    imported_names.append(_node_text(alias_target))
            elif child.type == "wildcard_import":
                imported_names.append("*")
        if module_name:
            specs.append(
                ImportSpec(
                    path=path,
                    language="python",
                    module=module_name,
                    imported_names=tuple(imported_names),
                    is_relative=is_relative,
                    line=line,
                )
            )
    return specs


def _extract_js_ts_import(node: Node, path: str, language: str, line_count: int) -> list[ImportSpec]:
    """Extract ES module imports or CommonJS ``require(...)`` literals."""
    line, _ = _node_line_range(node, line_count)
    if node.type == "import_statement":
        source_node = node.child_by_field_name("source")
        module = _strip_quotes(_node_text(source_node))
        if not module:
            return []
        imported: list[str] = []
        # Bounded iterative scan of import clause identifiers.
        stack = [c for c in node.named_children if c != source_node]
        visited = 0
        while stack and visited < 128:
            cur = stack.pop()
            visited += 1
            if cur.type == "identifier":
                text = _node_text(cur)
                if text:
                    imported.append(text)
            else:
                stack.extend(reversed(cur.named_children))
        return [
            ImportSpec(
                path=path,
                language=language,
                module=module,
                imported_names=tuple(dict.fromkeys(imported)),
                is_relative=module.startswith("."),
                line=line,
            )
        ]

    if node.type == "call_expression":
        fn_node = node.child_by_field_name("function")
        if _node_text(fn_node) != "require":
            return []
        args = node.child_by_field_name("arguments")
        if args is None:
            return []
        for arg in args.named_children:
            if arg.type == "string":
                module = _strip_quotes(_node_text(arg))
                if module:
                    return [
                        ImportSpec(
                            path=path,
                            language=language,
                            module=module,
                            imported_names=(),
                            is_relative=module.startswith("."),
                            line=line,
                        )
                    ]
                break
    return []


def _extract_c_cpp_include(node: Node, path: str, language: str, line_count: int) -> list[ImportSpec]:
    """Extract C/C++ ``#include`` directives."""
    path_node = node.child_by_field_name("path")
    if path_node is None:
        return []
    raw_path = _node_text(path_node)
    module = _strip_quotes(raw_path)
    if not module:
        return []
    line, _ = _node_line_range(node, line_count)
    is_relative = raw_path.startswith('"')
    return [
        ImportSpec(
            path=path,
            language=language,
            module=module,
            imported_names=(),
            is_relative=is_relative,
            line=line,
        )
    ]


def _extract_tree_sitter(
    *,
    repo_name: str,
    scanned: ScannedFile,
    text: str,
    safe_bytes: bytes,
    line_count: int,
    invalid_utf8: bool,
) -> ParsedFileResult:
    """Parse *scanned* with Tree-sitter using iterative bounded DFS."""
    parser = _get_ts_parser(scanned.language)
    tree = parser.parse(safe_bytes)
    root = tree.root_node

    definitions: list[CodeSymbol] = []
    imports: list[ImportSpec] = []
    references: list[SymbolReference] = []
    error_lines: list[int] = []
    syntax_error_count = 0
    ast_node_limit_reached = False
    errors: list[str] = []

    def _add_symbol(node: Node, *, name: str, kind: str, container: str | None) -> None:
        clean_name = name.strip()
        if not clean_name:
            return
        qualified = f"{container}.{clean_name}" if container and kind == "method" else clean_name
        start_line, end_line = _node_line_range(node, line_count)
        snippet = _node_text(node) or qualified
        definitions.append(
            _make_code_symbol(
                repo_name=repo_name,
                path=scanned.path,
                name=qualified,
                kind=kind,
                start_line=start_line,
                end_line=end_line,
                snippet_text=snippet,
            )
        )

    lang = scanned.language
    # Stack items: (node, container_name)
    stack: list[tuple[Node, str | None]] = [(root, None)]
    visited_nodes = 0

    while stack:
        node, container = stack.pop()
        visited_nodes += 1
        if visited_nodes > MAX_AST_NODES_PER_FILE:
            ast_node_limit_reached = True
            errors.append(
                f"AST traversal node limit ({MAX_AST_NODES_PER_FILE}) reached in {scanned.path}"
            )
            break

        ntype = node.type
        next_container = container

        if ntype == "ERROR" or node.is_missing:
            syntax_error_count += 1
            err_line, _ = _node_line_range(node, line_count)
            if len(error_lines) < MAX_SYNTAX_ERROR_LINES_RECORDED and err_line not in error_lines:
                error_lines.append(err_line)

        if lang == "python":
            if ntype == "class_definition":
                cname = _node_text(node.child_by_field_name("name"))
                _add_symbol(node, name=cname, kind="class", container=container)
                if cname:
                    next_container = cname
                    supers = node.child_by_field_name("superclasses")
                    if supers is not None:
                        for child in supers.named_children:
                            base_name = _leaf_identifier(child)
                            if base_name:
                                base_line, _ = _node_line_range(child, line_count)
                                references.append(
                                    SymbolReference(
                                        path=scanned.path,
                                        name=base_name,
                                        reference_kind="inheritance",
                                        line=base_line,
                                        source="tree_sitter",
                                        container_name=cname,
                                    )
                                )
            elif ntype == "function_definition":
                fname = _node_text(node.child_by_field_name("name"))
                kind = "method" if container is not None else "function"
                _add_symbol(node, name=fname, kind=kind, container=container)
            elif ntype in {"import_statement", "import_from_statement"}:
                imports.extend(_extract_python_import(node, scanned.path, line_count))
            elif ntype == "call":
                func_node = node.child_by_field_name("function")
                receiver: str | None = None
                callee = ""
                if func_node is not None and func_node.type == "attribute":
                    receiver = _node_text(func_node.child_by_field_name("object")).strip() or None
                    callee = _node_text(func_node.child_by_field_name("attribute")).strip()
                else:
                    callee = _leaf_identifier(func_node)
                if callee:
                    call_line, _ = _node_line_range(node, line_count)
                    references.append(
                        SymbolReference(
                            path=scanned.path,
                            name=callee,
                            reference_kind="call",
                            line=call_line,
                            source="tree_sitter",
                            receiver=receiver,
                            container_name=container,
                        )
                    )

        elif lang in {"javascript", "typescript", "tsx"}:
            if ntype == "class_declaration":
                cname = _node_text(node.child_by_field_name("name"))
                _add_symbol(node, name=cname, kind="class", container=container)
                if cname:
                    next_container = cname
            elif ntype in {"interface_declaration", "type_alias_declaration", "enum_declaration"}:
                tname = _node_text(node.child_by_field_name("name"))
                kind_map = {
                    "interface_declaration": "interface",
                    "type_alias_declaration": "type",
                    "enum_declaration": "enum",
                }
                _add_symbol(node, name=tname, kind=kind_map[ntype], container=container)
            elif ntype in {"function_declaration", "generator_function_declaration"}:
                fname = _node_text(node.child_by_field_name("name"))
                _add_symbol(node, name=fname, kind="function", container=container)
            elif ntype in {"method_definition", "method_signature"}:
                mname = _node_text(node.child_by_field_name("name"))
                _add_symbol(node, name=mname, kind="method", container=container)
            elif ntype == "variable_declarator":
                val = node.child_by_field_name("value")
                if val is not None and val.type in {"arrow_function", "function_expression", "function"}:
                    vname = _node_text(node.child_by_field_name("name"))
                    _add_symbol(node, name=vname, kind="function", container=container)
            elif ntype == "import_statement":
                imports.extend(_extract_js_ts_import(node, scanned.path, lang, line_count))
            elif ntype == "call_expression":
                req_imports = _extract_js_ts_import(node, scanned.path, lang, line_count)
                imports.extend(req_imports)
                func_node = node.child_by_field_name("function")
                js_receiver: str | None = None
                if func_node is not None and func_node.type == "member_expression":
                    js_receiver = _node_text(func_node.child_by_field_name("object")).strip() or None
                    callee = _node_text(func_node.child_by_field_name("property")).strip()
                else:
                    callee = _leaf_identifier(func_node)
                if callee:
                    call_line, _ = _node_line_range(node, line_count)
                    references.append(
                        SymbolReference(
                            path=scanned.path,
                            name=callee,
                            reference_kind="call",
                            line=call_line,
                            source="tree_sitter",
                            receiver=js_receiver,
                            container_name=container,
                        )
                    )
            elif ntype == "new_expression":
                ctor = _leaf_identifier(node.child_by_field_name("constructor"))
                if ctor:
                    call_line, _ = _node_line_range(node, line_count)
                    references.append(
                        SymbolReference(
                            path=scanned.path,
                            name=ctor,
                            reference_kind="instantiation",
                            line=call_line,
                            source="tree_sitter",
                            container_name=container,
                        )
                    )

        elif lang == "java":
            if ntype in {
                "class_declaration",
                "interface_declaration",
                "enum_declaration",
                "record_declaration",
            }:
                cname = _node_text(node.child_by_field_name("name"))
                kind_map = {
                    "class_declaration": "class",
                    "interface_declaration": "interface",
                    "enum_declaration": "enum",
                    "record_declaration": "class",
                }
                _add_symbol(node, name=cname, kind=kind_map[ntype], container=container)
                if cname:
                    next_container = cname
            elif ntype in {"method_declaration", "constructor_declaration"}:
                mname = _node_text(node.child_by_field_name("name"))
                kind = "constructor" if ntype == "constructor_declaration" else "method"
                _add_symbol(node, name=mname, kind=kind, container=container)
            elif ntype == "import_declaration":
                raw_imp = _node_text(node)
                cleaned = re.sub(r"^import\s+(?:static\s+)?", "", raw_imp).rstrip(";").strip()
                if cleaned:
                    imp_line, _ = _node_line_range(node, line_count)
                    imports.append(
                        ImportSpec(
                            path=scanned.path,
                            language="java",
                            module=cleaned,
                            imported_names=(cleaned.rsplit(".", 1)[-1],) if "." in cleaned else (),
                            is_relative=False,
                            line=imp_line,
                        )
                    )
            elif ntype == "method_invocation":
                obj_node = node.child_by_field_name("object")
                java_receiver = _node_text(obj_node).strip() or None if obj_node is not None else None
                callee = _node_text(node.child_by_field_name("name"))
                if callee:
                    call_line, _ = _node_line_range(node, line_count)
                    references.append(
                        SymbolReference(
                            path=scanned.path,
                            name=callee,
                            reference_kind="call",
                            line=call_line,
                            source="tree_sitter",
                            receiver=java_receiver,
                            container_name=container,
                        )
                    )
            elif ntype == "object_creation_expression":
                type_name = _leaf_identifier(node.child_by_field_name("type"))
                if type_name:
                    call_line, _ = _node_line_range(node, line_count)
                    references.append(
                        SymbolReference(
                            path=scanned.path,
                            name=type_name,
                            reference_kind="instantiation",
                            line=call_line,
                            source="tree_sitter",
                        )
                    )

        elif lang in {"c", "cpp"}:
            if lang == "cpp" and ntype == "namespace_definition":
                ns_name = _node_text(node.child_by_field_name("name"))
                if ns_name:
                    _add_symbol(node, name=ns_name, kind="namespace", container=container)
                    next_container = ns_name
            elif lang == "cpp" and ntype == "class_specifier":
                if node.child_by_field_name("body") is not None:
                    cname = _node_text(node.child_by_field_name("name"))
                    _add_symbol(node, name=cname, kind="class", container=container)
                    if cname:
                        next_container = cname
            elif ntype == "struct_specifier":
                if node.child_by_field_name("body") is not None:
                    sname = _node_text(node.child_by_field_name("name"))
                    _add_symbol(node, name=sname, kind="struct", container=container)
                    if sname:
                        next_container = sname
            elif ntype == "enum_specifier":
                if node.child_by_field_name("body") is not None:
                    ename = _node_text(node.child_by_field_name("name"))
                    _add_symbol(node, name=ename, kind="enum", container=container)
            elif ntype == "type_definition":
                tname = _c_declarator_name(node.child_by_field_name("declarator"))
                _add_symbol(node, name=tname, kind="type", container=container)
            elif ntype == "function_definition":
                decl = node.child_by_field_name("declarator")
                fname = _c_declarator_name(decl)
                raw_decl = _node_text(decl)
                is_method = container is not None or "::" in raw_decl
                method_container = container
                if is_method and method_container is None and "::" in raw_decl:
                    prefix = raw_decl.split("(", 1)[0].rsplit("::", 1)[0].strip()
                    method_container = prefix or None
                _add_symbol(
                    node,
                    name=fname,
                    kind="method" if is_method else "function",
                    container=method_container,
                )
            elif ntype == "preproc_include":
                imports.extend(_extract_c_cpp_include(node, scanned.path, lang, line_count))
            elif ntype == "call_expression":
                callee = _leaf_identifier(node.child_by_field_name("function"))
                if callee:
                    call_line, _ = _node_line_range(node, line_count)
                    references.append(
                        SymbolReference(
                            path=scanned.path,
                            name=callee,
                            reference_kind="call",
                            line=call_line,
                            source="tree_sitter",
                        )
                    )

        elif lang == "go":
            if ntype == "function_declaration":
                fname = _node_text(node.child_by_field_name("name"))
                _add_symbol(node, name=fname, kind="function", container=None)
            elif ntype == "method_declaration":
                mname = _node_text(node.child_by_field_name("name"))
                recv_node = node.child_by_field_name("receiver")
                recv_type = ""
                if recv_node is not None:
                    for child in recv_node.named_children:
                        for sub in [child, *child.named_children]:
                            if sub.type == "type_identifier":
                                recv_type = _node_text(sub)
                                break
                            if sub.type == "pointer_type":
                                recv_type = _leaf_identifier(sub.named_children[0] if sub.named_children else None)
                                break
                _add_symbol(node, name=mname, kind="method", container=recv_type or None)
            elif ntype == "type_spec":
                tname = _node_text(node.child_by_field_name("name"))
                tnode = node.child_by_field_name("type")
                tkind = "type"
                if tnode is not None:
                    if tnode.type == "struct_type":
                        tkind = "struct"
                    elif tnode.type == "interface_type":
                        tkind = "interface"
                _add_symbol(node, name=tname, kind=tkind, container=None)
            elif ntype == "import_spec":
                mod = _strip_quotes(_node_text(node.child_by_field_name("path")))
                if mod:
                    imp_line, _ = _node_line_range(node, line_count)
                    imports.append(
                        ImportSpec(
                            path=scanned.path,
                            language="go",
                            module=mod,
                            imported_names=(),
                            is_relative=mod.startswith("."),
                            line=imp_line,
                        )
                    )
            elif ntype == "call_expression":
                callee = _leaf_identifier(node.child_by_field_name("function"))
                if callee:
                    call_line, _ = _node_line_range(node, line_count)
                    references.append(
                        SymbolReference(
                            path=scanned.path,
                            name=callee,
                            reference_kind="call",
                            line=call_line,
                            source="tree_sitter",
                        )
                    )

        elif lang == "rust":
            if ntype in {"struct_item", "enum_item", "trait_item"}:
                sname = _node_text(node.child_by_field_name("name"))
                kind = ntype.removesuffix("_item")
                _add_symbol(node, name=sname, kind=kind, container=container)
                if sname and ntype == "trait_item":
                    next_container = sname
            elif ntype == "impl_item":
                tname = _leaf_identifier(node.child_by_field_name("type"))
                if tname:
                    _add_symbol(node, name=tname, kind="impl", container=None)
                    next_container = tname
            elif ntype == "mod_item":
                mname = _node_text(node.child_by_field_name("name"))
                body = node.child_by_field_name("body")
                if mname:
                    if body is None:
                        imp_line, _ = _node_line_range(node, line_count)
                        imports.append(
                            ImportSpec(
                                path=scanned.path,
                                language="rust",
                                module=mname,
                                imported_names=(),
                                is_relative=True,
                                line=imp_line,
                            )
                        )
                    else:
                        _add_symbol(node, name=mname, kind="module", container=container)
                        next_container = mname
            elif ntype in {"function_item", "function_signature_item"}:
                fname = _node_text(node.child_by_field_name("name"))
                kind = "method" if container is not None else "function"
                _add_symbol(node, name=fname, kind=kind, container=container)
            elif ntype == "use_declaration":
                arg = _node_text(node.child_by_field_name("argument"))
                if arg:
                    imp_line, _ = _node_line_range(node, line_count)
                    imports.append(
                        ImportSpec(
                            path=scanned.path,
                            language="rust",
                            module=arg,
                            imported_names=(),
                            is_relative=arg.startswith(("crate::", "self::", "super::")),
                            line=imp_line,
                        )
                    )
            elif ntype == "call_expression":
                callee = _leaf_identifier(node.child_by_field_name("function"))
                if callee:
                    call_line, _ = _node_line_range(node, line_count)
                    references.append(
                        SymbolReference(
                            path=scanned.path,
                            name=callee,
                            reference_kind="call",
                            line=call_line,
                            source="tree_sitter",
                        )
                    )
            elif ntype == "macro_invocation":
                macro_name = _leaf_identifier(node.child_by_field_name("macro"))
                if macro_name:
                    call_line, _ = _node_line_range(node, line_count)
                    references.append(
                        SymbolReference(
                            path=scanned.path,
                            name=macro_name,
                            reference_kind="macro_invocation",
                            line=call_line,
                            source="tree_sitter",
                        )
                    )

        # Push children in reverse order so DFS preserves source line/column order.
        for child in reversed(node.children):
            stack.append((child, next_container))

    has_syntax_errors = bool(root.has_error) or syntax_error_count > 0
    if has_syntax_errors and syntax_error_count == 0:
        syntax_error_count = 1

    definitions.sort(key=lambda s: (s.start_line, s.end_line, s.kind, s.name, s.symbol_id))
    imports.sort(key=lambda i: (i.line, i.module, i.imported_names))
    references.sort(key=lambda r: (r.line, r.reference_kind, r.name))

    return ParsedFileResult(
        path=scanned.path,
        language=scanned.language,
        analysis_mode="tree_sitter",
        size_bytes=scanned.size_bytes,
        line_count=line_count,
        is_empty=False,
        invalid_utf8=invalid_utf8,
        limited_analysis=ast_node_limit_reached,
        fallback_reason="ast_node_limit" if ast_node_limit_reached else None,
        has_syntax_errors=has_syntax_errors,
        syntax_error_count=syntax_error_count,
        syntax_error_lines=tuple(error_lines),
        ast_node_limit_reached=ast_node_limit_reached,
        definitions=tuple(definitions),
        imports=tuple(imports),
        references=tuple(references),
        lexical_tokens=(),
        errors=tuple(errors),
    )


def _extract_lexical_fallback(
    *,
    scanned: ScannedFile,
    text: str,
    line_count: int,
    invalid_utf8: bool,
    reason: str,
    errors: tuple[str, ...] = (),
) -> ParsedFileResult:
    """Bounded lexical scan for unsupported code languages or parser failures.

    Produces ``LexicalToken`` and ``SymbolReference(source="lexical_fallback")``
    entries only; never fabricates ``CodeSymbol`` definitions or ``ImportSpec``s.
    """
    first_line: dict[str, int] = {}
    counts: Counter[str] = Counter()
    for line_no, line in enumerate(text.splitlines(), start=1):
        for match in _IDENT_RE.finditer(line):
            ident = match.group(0)
            if ident.lower() in _LEXICAL_STOPWORDS:
                continue
            counts[ident] += 1
            if ident not in first_line:
                first_line[ident] = line_no

    sorted_idents = sorted(counts.keys(), key=lambda ident: (first_line[ident], ident))
    bounded_idents = sorted_idents[:MAX_LEXICAL_TOKENS_PER_FILE]

    lexical_tokens = tuple(
        LexicalToken(
            path=scanned.path,
            identifier=ident,
            line=first_line[ident],
            occurrences=counts[ident],
        )
        for ident in bounded_idents
    )
    references = tuple(
        SymbolReference(
            path=scanned.path,
            name=ident,
            reference_kind="lexical_identifier",
            line=first_line[ident],
            source="lexical_fallback",
        )
        for ident in bounded_idents
    )

    return ParsedFileResult(
        path=scanned.path,
        language=scanned.language,
        analysis_mode="lexical_fallback",
        size_bytes=scanned.size_bytes,
        line_count=line_count,
        is_empty=(line_count == 0),
        invalid_utf8=invalid_utf8,
        limited_analysis=True,
        fallback_reason=reason,
        has_syntax_errors=False,
        syntax_error_count=0,
        syntax_error_lines=(),
        ast_node_limit_reached=False,
        definitions=(),
        imports=(),
        references=references,
        lexical_tokens=lexical_tokens,
        errors=errors,
    )


def _resolve_import_target(
    imp: ImportSpec,
    *,
    known_paths: set[str],
    language_paths: dict[str, list[str]],
) -> str | None:
    """Resolve an intra-repository *ImportSpec* strictly against *known_paths*.

    Returns ``None`` unless a concrete file committed on ``main`` matches.
    External libraries and unresolvable specifiers always return ``None``.
    """
    source_dir = posixpath.dirname(imp.path)
    lang = imp.language

    if lang in {"javascript", "typescript", "tsx"}:
        if not imp.is_relative:
            return None
        joined = posixpath.normpath(posixpath.join(source_dir, imp.module))
        if joined.startswith("../") or joined == "..":
            return None
        candidates = [
            joined,
            *(f"{joined}{ext}" for ext in (".js", ".mjs", ".cjs", ".jsx", ".ts", ".mts", ".cts", ".tsx")),
            *(f"{joined}/index{ext}" for ext in (".js", ".jsx", ".ts", ".tsx")),
        ]
        for cand in candidates:
            if cand in known_paths and cand != imp.path:
                return cand
        return None

    if lang == "python":
        raw_mod = imp.module.strip()
        if imp.is_relative:
            dots = len(raw_mod) - len(raw_mod.lstrip("."))
            remainder = raw_mod.lstrip(".")
            base_dir = source_dir
            for _ in range(max(0, dots - 1)):
                base_dir = posixpath.dirname(base_dir)
            rel_sub = remainder.replace(".", "/") if remainder else ""
            target_stem = posixpath.normpath(posixpath.join(base_dir, rel_sub)) if rel_sub else base_dir
            if target_stem in {".", ""}:
                target_stem = ""
            candidates = [
                f"{target_stem}.py" if target_stem else "",
                f"{target_stem}/__init__.py" if target_stem else "__init__.py",
            ]
            for cand in candidates:
                if cand and cand in known_paths and cand != imp.path:
                    return cand
            return None
        mod_path = raw_mod.replace(".", "/")
        candidates = [f"{mod_path}.py", f"{mod_path}/__init__.py", f"src/{mod_path}.py", f"src/{mod_path}/__init__.py"]
        for cand in candidates:
            if cand in known_paths and cand != imp.path:
                return cand
        # Match relative package imports when package root is one level below repo root.
        py_files = language_paths.get("python", ())
        suffixes = (f"/{mod_path}.py", f"/{mod_path}/__init__.py")
        matches = [p for p in py_files if p.endswith(suffixes) and p != imp.path]
        if len(matches) == 1:
            return matches[0]
        return None

    if lang in {"c", "cpp"}:
        if not imp.is_relative:
            return None
        cleaned = imp.module.lstrip("./")
        rel_cand = posixpath.normpath(posixpath.join(source_dir, imp.module))
        if not rel_cand.startswith("../") and rel_cand in known_paths and rel_cand != imp.path:
            return rel_cand
        # Handle `-Iinclude` style quoted project headers such as `"wal.hpp"` -> `include/wal.hpp`.
        matches = sorted(
            p for p in known_paths if (p == cleaned or p.endswith(f"/{cleaned}")) and p != imp.path
        )
        if len(matches) == 1:
            return matches[0]
        return None

    if lang == "java":
        mod_stem = imp.module.rstrip(".*")
        java_rel = f"{mod_stem.replace('.', '/')}.java"
        matches = sorted(
            p
            for p in language_paths.get("java", ())
            if (p == java_rel or p.endswith(f"/{java_rel}")) and p != imp.path
        )
        if len(matches) == 1:
            return matches[0]
        return None

    if lang == "rust":
        if not imp.is_relative:
            return None
        mod_clean = imp.module
        if "::" not in mod_clean and not mod_clean.startswith(("crate", "self", "super")):
            # `mod foo;` declaration
            for cand in (
                posixpath.normpath(posixpath.join(source_dir, f"{mod_clean}.rs")),
                posixpath.normpath(posixpath.join(source_dir, mod_clean, "mod.rs")),
            ):
                if cand in known_paths and cand != imp.path:
                    return cand
            return None
        stripped = re.sub(r"^(?:crate|self|super)::", "", mod_clean).split("::", 1)[0]
        for cand in (
            f"src/{stripped}.rs",
            f"src/{stripped}/mod.rs",
            posixpath.normpath(posixpath.join(source_dir, f"{stripped}.rs")),
        ):
            if cand in known_paths and cand != imp.path:
                return cand
        return None

    if lang == "go":
        if not imp.is_relative:
            return None
        joined = posixpath.normpath(posixpath.join(source_dir, imp.module))
        matches = sorted(
            p for p in language_paths.get("go", ()) if posixpath.dirname(p) == joined and p != imp.path
        )
        if matches:
            return matches[0]
        return None

    return None


def _build_resolved_relationships(
    file_results: tuple[ParsedFileResult, ...],
) -> tuple[ResolvedRelationship, ...]:
    """Derive concrete intra-repo relationships from resolved imports/includes only.

    Syntactic call references produce an ``imported_symbol_reference`` edge only
    when ``source_path`` has an established ``import_file`` relationship to
    ``target_path`` AND ``target_path`` defines that symbol name.
    """
    known_paths = {f.path for f in file_results}
    language_paths: dict[str, list[str]] = {}
    defs_by_file: dict[str, set[str]] = {}

    for f in file_results:
        language_paths.setdefault(f.language, []).append(f.path)
        def_names: set[str] = set()
        for sym in f.definitions:
            def_names.add(sym.name)
            if "." in sym.name:
                def_names.add(sym.name.rsplit(".", 1)[-1])
        defs_by_file[f.path] = def_names

    for paths in language_paths.values():
        paths.sort()

    relationships: list[ResolvedRelationship] = []
    imported_targets_by_file: dict[str, set[str]] = {}

    for f in file_results:
        for imp in f.imports:
            target = _resolve_import_target(
                imp,
                known_paths=known_paths,
                language_paths=language_paths,
            )
            if target is None:
                continue
            imported_targets_by_file.setdefault(f.path, set()).add(target)
            relationships.append(
                ResolvedRelationship(
                    source_path=f.path,
                    target_path=target,
                    relationship_kind="import_file",
                    symbol_name=None,
                    line=imp.line,
                    evidence="relative_import" if imp.is_relative else "intra_repo_module_import",
                )
            )

    for f in file_results:
        imported_targets = sorted(imported_targets_by_file.get(f.path, ()))
        if not imported_targets:
            continue
        for ref in f.references:
            if ref.source != "tree_sitter":
                continue
            matching_targets = [
                target for target in imported_targets if ref.name in defs_by_file.get(target, ())
            ]
            if len(matching_targets) == 1:
                relationships.append(
                    ResolvedRelationship(
                        source_path=f.path,
                        target_path=matching_targets[0],
                        relationship_kind="imported_symbol_reference",
                        symbol_name=ref.name,
                        line=ref.line,
                        evidence="import_file_plus_definition_match",
                    )
                )

    dedup: dict[tuple[str, str, str, str | None, int], ResolvedRelationship] = {}
    for rel in relationships:
        key = (rel.source_path, rel.target_path, rel.relationship_kind, rel.symbol_name, rel.line)
        if key not in dedup:
            dedup[key] = rel

    return tuple(dedup[k] for k in sorted(dedup))


def parse_repository(
    scan_result: RepoScanResult,
    *,
    repo_timeout_seconds: float | None = None,
    deadline_monotonic: float | None = None,
) -> RepoParseResult:
    """Deterministically parse all selected ``main`` blobs in *scan_result*."""
    started = time.monotonic()
    soft_cap = (
        REPO_SOFT_TIMEOUT_SECONDS
        if repo_timeout_seconds is None
        else max(0.001, float(repo_timeout_seconds))
    )
    effective_deadline = started + soft_cap
    if deadline_monotonic is not None:
        effective_deadline = min(effective_deadline, deadline_monotonic)

    sorted_files = sorted(scan_result.selected_files, key=lambda item: item.path)
    parsed_files: list[ParsedFileResult] = []
    all_definitions: list[CodeSymbol] = []
    all_imports: list[ImportSpec] = []
    all_references: list[SymbolReference] = []
    all_lexical: list[LexicalToken] = []
    lang_counts: Counter[str] = Counter()
    repo_errors: list[str] = list(scan_result.errors)
    limits_triggered: set[str] = set(scan_result.limits_triggered)
    limited_analysis = scan_result.limited_analysis

    tree_sitter_files = 0
    lexical_fallback_files = 0
    non_code_skipped = 0
    timeout_skipped = 0
    syntax_error_files = 0
    total_syntax_errors = 0

    for scanned in sorted_files:
        lang_counts[scanned.language] += 1
        if time.monotonic() >= effective_deadline:
            timeout_skipped += 1
            limited_analysis = True
            limits_triggered.add("timeout")
            parsed_files.append(
                ParsedFileResult(
                    path=scanned.path,
                    language=scanned.language,
                    analysis_mode="timeout_skipped",
                    size_bytes=scanned.size_bytes,
                    line_count=0,
                    is_empty=(scanned.size_bytes == 0),
                    invalid_utf8=False,
                    limited_analysis=True,
                    fallback_reason="repo_timeout_cap",
                    errors=("Skipped parsing due to repository time budget",),
                )
            )
            continue

        if scanned.language in NON_CODE_LANGUAGES:
            non_code_skipped += 1
            _, _, line_count, invalid_utf8 = _decode_source_bytes(scanned.content_bytes)
            parsed_files.append(
                ParsedFileResult(
                    path=scanned.path,
                    language=scanned.language,
                    analysis_mode="non_code_skipped",
                    size_bytes=scanned.size_bytes,
                    line_count=line_count,
                    is_empty=(line_count == 0),
                    invalid_utf8=invalid_utf8,
                    limited_analysis=False,
                    fallback_reason="non_code_document",
                )
            )
            continue

        text, safe_bytes, line_count, invalid_utf8 = _decode_source_bytes(scanned.content_bytes)
        if line_count == 0:
            if scanned.language in TREE_SITTER_SUPPORTED_LANGUAGES:
                tree_sitter_files += 1
                mode: AnalysisMode = "tree_sitter"
                limited = False
                fb_reason = None
            else:
                lexical_fallback_files += 1
                mode = "lexical_fallback"
                limited = True
                limited_analysis = True
                limits_triggered.add("unsupported_language")
                limits_triggered.add("limited_analysis")
                fb_reason = f"unsupported_language:{scanned.language}"
            parsed_files.append(
                ParsedFileResult(
                    path=scanned.path,
                    language=scanned.language,
                    analysis_mode=mode,
                    size_bytes=scanned.size_bytes,
                    line_count=0,
                    is_empty=True,
                    invalid_utf8=invalid_utf8,
                    limited_analysis=limited,
                    fallback_reason=fb_reason,
                )
            )
            continue

        if scanned.language in TREE_SITTER_SUPPORTED_LANGUAGES:
            try:
                file_res = _extract_tree_sitter(
                    repo_name=scan_result.repo_name,
                    scanned=scanned,
                    text=text,
                    safe_bytes=safe_bytes,
                    line_count=line_count,
                    invalid_utf8=invalid_utf8,
                )
                tree_sitter_files += 1
                if file_res.has_syntax_errors:
                    syntax_error_files += 1
                    total_syntax_errors += file_res.syntax_error_count
                if file_res.limited_analysis:
                    limited_analysis = True
                    limits_triggered.add("limited_analysis")
            except Exception as exc:
                _LOGGER.warning("Tree-sitter parse failed for %s: %s", scanned.path, exc)
                lexical_fallback_files += 1
                limited_analysis = True
                limits_triggered.add("limited_analysis")
                file_res = _extract_lexical_fallback(
                    scanned=scanned,
                    text=text,
                    line_count=line_count,
                    invalid_utf8=invalid_utf8,
                    reason="tree_sitter_error",
                    errors=(f"Tree-sitter error: {exc}",),
                )
        else:
            lexical_fallback_files += 1
            limited_analysis = True
            limits_triggered.add("unsupported_language")
            limits_triggered.add("limited_analysis")
            file_res = _extract_lexical_fallback(
                scanned=scanned,
                text=text,
                line_count=line_count,
                invalid_utf8=invalid_utf8,
                reason=f"unsupported_language:{scanned.language}",
            )

        parsed_files.append(file_res)
        all_definitions.extend(file_res.definitions)
        all_imports.extend(file_res.imports)
        all_references.extend(file_res.references)
        all_lexical.extend(file_res.lexical_tokens)

    file_tuple = tuple(parsed_files)
    resolved_rels = _build_resolved_relationships(file_tuple)
    all_definitions.sort(key=lambda s: (s.path, s.start_line, s.end_line, s.name, s.symbol_id))
    all_imports.sort(key=lambda i: (i.path, i.line, i.module, i.imported_names))
    all_references.sort(key=lambda r: (r.path, r.line, r.reference_kind, r.name, r.source))
    all_lexical.sort(key=lambda t: (t.path, t.line, t.identifier))

    elapsed = round(time.monotonic() - started, 6)
    return RepoParseResult(
        repo_name=scan_result.repo_name,
        files=file_tuple,
        definitions=tuple(all_definitions),
        imports=tuple(all_imports),
        references=tuple(all_references),
        lexical_tokens=tuple(all_lexical),
        resolved_relationships=resolved_rels,
        tree_sitter_file_count=tree_sitter_files,
        lexical_fallback_file_count=lexical_fallback_files,
        non_code_skipped_count=non_code_skipped,
        timeout_skipped_count=timeout_skipped,
        syntax_error_file_count=syntax_error_files,
        total_syntax_errors=total_syntax_errors,
        language_coverage=dict(sorted(lang_counts.items())),
        limited_analysis=limited_analysis,
        limits_triggered=tuple(sorted(limits_triggered)),
        errors=tuple(repo_errors),
        elapsed_seconds=elapsed,
    )


def parse_repositories(
    scan_results: list[RepoScanResult] | tuple[RepoScanResult, ...],
    *,
    repo_timeout_seconds: float | None = None,
    total_timeout_seconds: float | None = None,
) -> list[RepoParseResult]:
    """Deterministically parse multiple repositories within a bounded total time cap."""
    total_cap = (
        TOTAL_REPO_TIMEOUT_SECONDS
        if total_timeout_seconds is None
        else max(0.001, float(total_timeout_seconds))
    )
    deadline = time.monotonic() + total_cap
    ordered_scans = sorted(scan_results, key=lambda item: item.repo_name)
    return [
        parse_repository(
            scan,
            repo_timeout_seconds=repo_timeout_seconds,
            deadline_monotonic=deadline,
        )
        for scan in ordered_scans
    ]


__all__ = [
    "AnalysisMode",
    "LEXICAL_FALLBACK_SOURCE",
    "MAX_AST_NODES_PER_FILE",
    "MAX_LEXICAL_TOKENS_PER_FILE",
    "NON_CODE_LANGUAGES",
    "TREE_SITTER_SUPPORTED_LANGUAGES",
    "ImportSpec",
    "LexicalToken",
    "ParsedFileResult",
    "RepoParseResult",
    "ResolvedRelationship",
    "SymbolReference",
    "parse_repositories",
    "parse_repository",
]
