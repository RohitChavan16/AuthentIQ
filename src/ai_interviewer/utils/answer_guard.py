"""Deterministic guard classifying empty, placeholder, generic filler, and question-echo answers.

Used consistently by both ``MockLLMRuntime`` and ``evaluator.grader`` (and defensive
checks in ``judgment``) so non-substantive text (such as ``starter-kit`` placeholder
answers, conversational acknowledgements like ``"Yes, I did that."``, or pure echoes
of the asked question) can never be credited as ``covered`` / ``specific_correct``.

Does not introduce numeric sufficiency scores, weights, or word-count thresholds.
"""

from __future__ import annotations

import re
from typing import Literal

from ai_interviewer.state_evidence.validators import normalize

NonSubstantiveReason = Literal[
    "empty",
    "placeholder",
    "generic_acknowledgement",
    "question_echo",
    "bare_assertion",
    "keyword_only",
]

_TOKEN_RE = re.compile(r"[a-z0-9_+#.'-]+")
_CHOICE_SEPARATOR_RE = re.compile(
    r"\b(?:or|vs\.?|versus|rather\s+than|instead\s+of)\b",
    re.IGNORECASE,
)
_INTERROGATIVE_PREFIX_RE = re.compile(
    r"^(?:do|does|did|is|are|was|were|can|could|would|should|have|has|had|will)\s+",
    re.IGNORECASE,
)
_RIGHT_CLAUSE_BREAK_RE = re.compile(
    r"[?;!\n,]|\b(?:and|for|in|to|with|on|when|where|if|during|before|after)\b",
    re.IGNORECASE,
)
_UNCERTAINTY_OR_ECHO_TOKENS: frozenset[str] = frozenset(
    {
        "cannot",
        "can't",
        "cant",
        "couldn't",
        "didn't",
        "didnt",
        "don't",
        "dont",
        "forget",
        "forgot",
        "guess",
        "how",
        "idk",
        "maybe",
        "probably",
        "remember",
        "unsure",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
    }
)

_PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bplaceholder\s+answer\b", re.IGNORECASE),
    re.compile(r"\breplace\s+(?:this\s+)?with\s+what\s+the\s+candidate\s+said\b", re.IGNORECASE),
    re.compile(r"\breplace\s+(?:this\s+)?with\s+candidate(?:\s+answer)?\b", re.IGNORECASE),
    re.compile(
        r"^\[?\s*(?:placeholder|tbd|todo|n/?a|sample\s+answer|example\s+answer|dummy\s+answer|test\s+answer)\s*\]?[.!]*$",
        re.IGNORECASE,
    ),
)

_BARE_OWNERSHIP_ASSERTION_RE = re.compile(
    r"^(?:yes[,\s]+|yeah[,\s]+|actually[,\s]+|trust\s+me[,\s]+)?"
    r"(?:i\s+)?(?:personally\s+|solely\s+|individually\s+)?"
    r"(?:wrote|built|created|implemented|authored|did|made|coded|owned)\s+"
    r"(?:it|this|that|everything|all\s+of\s+it|the\s+(?:whole|entire)\s+"
    r"(?:thing|project|repo|repository|code|app|system|feature))"
    r"(?:\s+(?:by\s+myself|myself|alone|on\s+my\s+own))?[.!]*$",
    re.IGNORECASE,
)

_BARE_FEATURE_CLAIM_RE = re.compile(
    r"^(?:yes[,\s]+|yeah[,\s]+|actually[,\s]+|trust\s+me[,\s]+)?"
    r"i\s+(?:personally\s+|solely\s+|individually\s+)?"
    r"(?:wrote|built|created|implemented|authored|coded|owned)\s+"
    r"(?:the\s+|a\s+|an\s+)?[a-z0-9_.-]+(?:\s+[a-z0-9_.-]+){0,2}"
    r"(?:\s*[\u2014\u2013-]\s*[a-z0-9_./+-]+)?[.!]*$",
    re.IGNORECASE,
)

_MECHANISM_CUES_RE = re.compile(
    r"\b(?:by|using|with|via|through|because|since|so|that|which|where|when|for|to|from|into|"
    r"on|in|after|before|over|under|against|between)\b",
    re.IGNORECASE,
)

_DIRECT_FACTUAL_WHICH_WHAT_RE = re.compile(
    r"^\s*(?:which|what)\b",
    re.IGNORECASE,
)

_TECH_BUZZWORD_TOKENS: frozenset[str] = frozenset(
    {
        "api",
        "asyncio",
        "c",
        "c++",
        "cache",
        "caching",
        "cli",
        "css",
        "csv",
        "database",
        "db",
        "django",
        "docker",
        "express",
        "fastapi",
        "flask",
        "git",
        "go",
        "graphql",
        "grpc",
        "html",
        "http",
        "https",
        "java",
        "javascript",
        "js",
        "json",
        "jwt",
        "kafka",
        "kubernetes",
        "linux",
        "mongodb",
        "mysql",
        "node",
        "nodejs",
        "node.js",
        "nosql",
        "oauth",
        "orm",
        "postgres",
        "postgresql",
        "python",
        "raft",
        "react",
        "redis",
        "rest",
        "rust",
        "sql",
        "sqlite",
        "tcp",
        "tls",
        "ts",
        "typescript",
        "udp",
        "unittest",
        "pytest",
    }
)

_GENERIC_OR_ACK_TOKENS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "actually",
        "add",
        "added",
        "agree",
        "agreed",
        "all",
        "also",
        "am",
        "an",
        "and",
        "answer",
        "any",
        "anything",
        "are",
        "aren't",
        "as",
        "at",
        "basically",
        "be",
        "been",
        "being",
        "believe",
        "build",
        "built",
        "but",
        "by",
        "can",
        "cannot",
        "cant",
        "can't",
        "change",
        "changed",
        "code",
        "component",
        "correct",
        "could",
        "couldn't",
        "cover",
        "covered",
        "create",
        "created",
        "definitely",
        "detail",
        "details",
        "did",
        "didn't",
        "didnt",
        "do",
        "does",
        "doesn't",
        "doesnt",
        "don't",
        "dont",
        "done",
        "each",
        "everything",
        "explain",
        "explained",
        "false",
        "feature",
        "file",
        "files",
        "fine",
        "fix",
        "fixed",
        "for",
        "forget",
        "forgot",
        "from",
        "functionality",
        "good",
        "great",
        "guess",
        "had",
        "hadn't",
        "handle",
        "handled",
        "has",
        "hasn't",
        "have",
        "haven't",
        "here",
        "how",
        "i",
        "i'd",
        "i'll",
        "i'm",
        "i've",
        "id",
        "idea",
        "idk",
        "if",
        "im",
        "implement",
        "implementation",
        "implemented",
        "in",
        "info",
        "information",
        "is",
        "isn't",
        "it",
        "it's",
        "its",
        "ive",
        "just",
        "know",
        "made",
        "make",
        "many",
        "maybe",
        "me",
        "mine",
        "module",
        "more",
        "most",
        "much",
        "my",
        "n/a",
        "na",
        "nah",
        "nice",
        "no",
        "none",
        "nope",
        "not",
        "nothing",
        "of",
        "ok",
        "okay",
        "on",
        "one",
        "or",
        "our",
        "ours",
        "part",
        "parts",
        "pass",
        "piece",
        "point",
        "probably",
        "project",
        "projects",
        "question",
        "really",
        "remember",
        "reply",
        "response",
        "right",
        "said",
        "same",
        "say",
        "should",
        "shouldn't",
        "skip",
        "so",
        "some",
        "something",
        "stuff",
        "sure",
        "system",
        "that",
        "that's",
        "thats",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "they're",
        "thing",
        "things",
        "think",
        "this",
        "those",
        "to",
        "too",
        "totally",
        "true",
        "two",
        "unclear",
        "unknown",
        "update",
        "updated",
        "use",
        "used",
        "valid",
        "very",
        "was",
        "wasn't",
        "way",
        "we",
        "we're",
        "well",
        "were",
        "weren't",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "won't",
        "work",
        "worked",
        "would",
        "wouldn't",
        "write",
        "wrote",
        "yeah",
        "yep",
        "yes",
        "you",
        "you're",
        "your",
        "yup",
    }
)


def _extract_clean_tokens(text: str) -> list[str]:
    norm = normalize(text).lower().replace("\u2019", "'")
    out: list[str] = []
    for raw in _TOKEN_RE.findall(norm):
        tok = raw.strip(".,!?;:\"'()[]{}")
        if tok:
            out.append(tok)
    return out


def _tokens_match_or_stem_echo(answer_tok: str, question_tokens: set[str]) -> bool:
    if answer_tok in question_tokens:
        return True
    if len(answer_tok) >= 5:
        prefix = answer_tok[:5]
        return any(len(q) >= 5 and q[:5] == prefix for q in question_tokens)
    return False


def _is_direct_choice_selection(
    *,
    norm_answer: str,
    asked_text: str,
    ans_tokens: list[str],
    ans_content: list[str],
    q_content: set[str],
) -> bool:
    """Return True when a short answer directly selects one branch of a choice question."""
    norm_asked = normalize(asked_text)
    if not norm_asked or norm_answer == norm_asked or norm_answer.endswith("?"):
        return False
    if any(tok in _UNCERTAINTY_OR_ECHO_TOKENS for tok in ans_tokens):
        return False
    # Explicit uncertainty phrases containing generic words like "not sure" / "no idea".
    lower_ans = norm_answer.lower().replace("\u2019", "'")
    if re.search(r"\b(?:not\s+sure|no\s+idea|do\s+not\s+know|not\s+certain)\b", lower_ans):
        return False
    # Truncated question echoes like "Does find_tags use regex" or "Did you use Python" do not assert an answer.
    if _INTERROGATIVE_PREFIX_RE.match(lower_ans):
        return False
    # If the answer itself echoes an alternative connector ("regex or string splitting"), it is not resolving the choice.
    if _CHOICE_SEPARATOR_RE.search(lower_ans):
        return False

    sep_matches = list(_CHOICE_SEPARATOR_RE.finditer(asked_text))
    if not sep_matches:
        return False

    unique_ans = set(ans_content)
    # Must be a strict proper subset of the question's content tokens.
    if not unique_ans or len(unique_ans) >= len(q_content):
        return False

    # Verify at least one offered alternative group is selected while at least one is omitted.
    for match in sep_matches:
        left_segment = re.split(r"[?;:\n]", asked_text[: match.start()])[-1].rstrip(" ,")
        comma_parts = [part.strip() for part in left_segment.split(",") if part.strip()]
        left_option_groups: list[set[str]] = []
        for idx in range(len(comma_parts) - 1, -1, -1):
            chunk_tokens = _extract_clean_tokens(comma_parts[idx])
            if not chunk_tokens:
                break
            chunk_anchor_tokens: set[str] = set()
            hit_generic = False
            for tok in reversed(chunk_tokens):
                if tok in _GENERIC_OR_ACK_TOKENS:
                    if chunk_anchor_tokens:
                        hit_generic = True
                        break
                    continue
                chunk_anchor_tokens.add(tok)
            if chunk_anchor_tokens:
                left_option_groups.append(chunk_anchor_tokens)
            if hit_generic or not chunk_anchor_tokens:
                # Reached the verb/subject phrase before the comma list; do not cross earlier commas.
                break

        right_raw = asked_text[match.end() :]
        right_cut = _RIGHT_CLAUSE_BREAK_RE.search(right_raw)
        if right_cut is not None:
            right_raw = right_raw[: right_cut.start()]
        right_anchors = {
            tok
            for tok in _extract_clean_tokens(right_raw)
            if tok not in _GENERIC_OR_ACK_TOKENS
        }
        if not left_option_groups or not right_anchors:
            continue
        option_groups = [*left_option_groups, right_anchors]
        matched_groups = sum(
            1
            for grp in option_groups
            if any(_tokens_match_or_stem_echo(a, grp) for a in unique_ans)
        )
        if 0 < matched_groups < len(option_groups):
            return True
    return False


def classify_non_substantive_answer(
    candidate_answer: str,
    *,
    asked_text: str = "",
) -> NonSubstantiveReason | None:
    """Return a non-substantive classification or ``None`` when substantive content exists."""
    norm_answer = normalize(candidate_answer)
    if not norm_answer:
        return "empty"

    for pat in _PLACEHOLDER_PATTERNS:
        if pat.search(norm_answer):
            return "placeholder"

    ans_tokens = _extract_clean_tokens(norm_answer)
    if not ans_tokens:
        return "empty"

    ans_content = [tok for tok in ans_tokens if tok not in _GENERIC_OR_ACK_TOKENS]
    if not ans_content:
        return "generic_acknowledgement"

    if _BARE_OWNERSHIP_ASSERTION_RE.fullmatch(norm_answer):
        return "bare_assertion"
    if _BARE_FEATURE_CLAIM_RE.fullmatch(norm_answer) and not _MECHANISM_CUES_RE.search(norm_answer):
        return "bare_assertion"

    if normalize(asked_text):
        q_content = {
            tok for tok in _extract_clean_tokens(asked_text) if tok not in _GENERIC_OR_ACK_TOKENS
        }
        if q_content and all(
            _tokens_match_or_stem_echo(tok, q_content) for tok in ans_content
        ):
            if _is_direct_choice_selection(
                norm_answer=norm_answer,
                asked_text=asked_text,
                ans_tokens=ans_tokens,
                ans_content=ans_content,
                q_content=q_content,
            ):
                return None
            return "question_echo"

    # Pure technology/buzzword list with no explanatory reasoning or mechanism
    if 1 <= len(ans_content) <= 4 and all(tok in _TECH_BUZZWORD_TOKENS for tok in ans_content):
        if len(ans_content) == 1 and normalize(asked_text) and _DIRECT_FACTUAL_WHICH_WHAT_RE.match(asked_text):
            return None
        return "keyword_only"

    return None


__all__ = [
    "NonSubstantiveReason",
    "classify_non_substantive_answer",
]
