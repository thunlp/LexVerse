"""Deterministic task-level answer normalization for LawBench (post-agent, pre-verifier).

Keeps original task prompts, reference answers, and official verifier scoring untouched.
Never reads reference answers. Always returns structured audit metadata alongside the
normalized answer so raw trajectories and violation diagnostics are preserved.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
from typing import Any

NORMALIZATION_VERSION = "v1"

_AMOUNT_TAG_RE = re.compile(r"\[金额\](.*?)<eoa>", re.DOTALL)
_AMOUNT_VALUE_RE = re.compile(r"^(\d+(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(万|亿)?\s*元?$")
_CHOICE_TAG_RE = re.compile(r"\[正确答案\]\s*([A-D])\s*<eoa>")
_LABEL_TAG_RE = re.compile(r"\[类别\](.*?)<eoa>", re.DOTALL)
_UNIT_MULTIPLIERS = {"万": Decimal("10000"), "亿": Decimal("100000000")}
_EXAMPLE_MARKERS = ("例如", "比如", "示例", "e.g.", "example")


def _record(
    raw_answer: str,
    submitted_answer: str,
    *,
    applied_rules: list[str] | None = None,
    changed: bool = False,
    skip_reason: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "raw_answer": raw_answer,
        "submitted_answer": submitted_answer,
        "normalization_version": NORMALIZATION_VERSION,
        "applied_rules": list(applied_rules or []),
        "changed": changed,
    }
    if skip_reason is not None:
        out["skip_reason"] = skip_reason
    if details:
        out["details"] = details
    return out


def _single_match(pattern: re.Pattern[str], text: str, tag_name: str) -> tuple[re.Match[str] | None, str | None]:
    matches = list(pattern.finditer(text))
    if not matches:
        return None, f"missing_{tag_name}_tag"
    if len(matches) > 1:
        return None, f"multiple_{tag_name}_tags"
    return matches[0], None


def normalize_3_7_amount(raw_answer: str) -> dict[str, Any]:
    """Rule 2.1: Normalize a unique [金额]...<eoa> value to yuan without 万/亿 or commas."""
    match, err = _single_match(_AMOUNT_TAG_RE, raw_answer, "amount")
    if err or match is None:
        return _record(raw_answer, raw_answer, skip_reason=err)

    parsed = _AMOUNT_VALUE_RE.fullmatch(match.group(1).strip())
    if not parsed:
        return _record(raw_answer, raw_answer, skip_reason="unsupported_amount_expression")

    num_str, unit = parsed.group(1), parsed.group(2)
    try:
        val = Decimal(num_str.replace(",", ""))
    except InvalidOperation:
        return _record(raw_answer, raw_answer, skip_reason="invalid_decimal")

    if unit:
        val *= _UNIT_MULTIPLIERS[unit]
    formatted = format(val, "f")
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    normalized_tag = f"[金额]{formatted}元<eoa>"
    if match.group(0) == normalized_tag:
        return _record(raw_answer, raw_answer)

    submitted = raw_answer[: match.start()] + normalized_tag + raw_answer[match.end() :]
    return _record(
        raw_answer,
        submitted,
        applied_rules=["amount_to_yuan"],
        changed=True,
        details={"before_tag": match.group(0), "after_tag": normalized_tag},
    )


def normalize_choice_extract(raw_answer: str) -> dict[str, Any]:
    """Rule 2.2: Extract a unique valid [正确答案]X<eoa> when surrounded by extra text."""
    match, err = _single_match(_CHOICE_TAG_RE, raw_answer, "choice")
    if err or match is None:
        return _record(raw_answer, raw_answer, skip_reason=err)

    prefix = raw_answer[max(0, match.start() - 12) : match.start()]
    if any(marker in prefix for marker in _EXAMPLE_MARKERS):
        return _record(raw_answer, raw_answer, skip_reason="example_citation_detected")

    normalized = f"[正确答案]{match.group(1)}<eoa>"
    if raw_answer == normalized:
        return _record(raw_answer, raw_answer)

    return _record(
        raw_answer,
        normalized,
        applied_rules=["extract_unique_final_answer"],
        changed=True,
        details={"extracted": normalized, "raw_len": len(raw_answer)},
    )


def _extract_2_10_target_sentence(origin_prompt: str) -> str | None:
    for marker in ("句子：\n", "句子:\n", "句子：", "句子:"):
        if marker in origin_prompt:
            return origin_prompt.rsplit(marker, 1)[-1].strip() or None
    return None


def normalize_2_10_trigger_order(raw_answer: str, origin_prompt: str) -> dict[str, Any]:
    """Rule 2.3: Sort predicted triggers by their unique character position in the source sentence."""
    sentence = _extract_2_10_target_sentence(origin_prompt)
    if not sentence:
        return _record(raw_answer, raw_answer, skip_reason="目标句子无法识别")

    stripped = raw_answer.strip()
    if not stripped or "\n" in stripped:
        return _record(raw_answer, raw_answer, skip_reason="格式含换行或为空")

    tokens = [tok.strip() for tok in stripped.split(";")]
    if len(tokens) <= 1:
        return _record(raw_answer, raw_answer)
    if any(not tok for tok in tokens):
        return _record(raw_answer, raw_answer, skip_reason="存在空项")
    if len(set(tokens)) != len(tokens):
        return _record(raw_answer, raw_answer, skip_reason="预测词重复")

    located: list[tuple[int, int, str]] = []
    for tok in tokens:
        hits = [(m.start(), m.end()) for m in re.finditer(re.escape(tok), sentence)]
        if not hits:
            return _record(raw_answer, raw_answer, skip_reason="未找到预测词", details={"missing": tok})
        if len(hits) > 1:
            return _record(raw_answer, raw_answer, skip_reason="预测词多次出现", details={"ambiguous": tok})
        located.append((hits[0][0], hits[0][1], tok))

    ordered = sorted(located, key=lambda item: item[0])
    if any(curr[0] < prev[1] for prev, curr in zip(ordered, ordered[1:])):
        return _record(raw_answer, raw_answer, skip_reason="位置歧义")

    reordered = ";".join(tok for _, _, tok in ordered)
    if reordered == stripped:
        return _record(raw_answer, raw_answer)

    return _record(
        raw_answer,
        reordered,
        applied_rules=["trigger_order_by_source"],
        changed=True,
        details={"positions": [{"token": tok, "start": s, "end": e} for s, e, tok in ordered]},
    )


def normalize_2_3_label_alias(raw_answer: str) -> dict[str, Any]:
    """Rule 2.4: Map exact label '婚后分居' -> '婚后分局' inside a unique [类别]...<eoa> tag."""
    match, err = _single_match(_LABEL_TAG_RE, raw_answer, "label")
    if err or match is None:
        return _record(raw_answer, raw_answer, skip_reason=err)

    parts = [p.strip() for p in match.group(1).split("、")]
    if not parts or any(not p for p in parts):
        return _record(raw_answer, raw_answer, skip_reason="malformed_label_list")

    mapped = ["婚后分局" if p == "婚后分居" else p for p in parts]
    if mapped == parts:
        return _record(raw_answer, raw_answer)

    normalized_tag = "[类别]" + "、".join(mapped) + "<eoa>"
    submitted = raw_answer[: match.start()] + normalized_tag + raw_answer[match.end() :]
    return _record(
        raw_answer,
        submitted,
        applied_rules=["label_alias_normalization"],
        changed=True,
        details={"replacements": [{"from": "婚后分居", "to": "婚后分局"} for p in parts if p == "婚后分居"]},
    )


def postprocess_answer(task_type: str, raw_answer: str, *, origin_prompt: str = "") -> dict[str, Any]:
    """Dispatch task-specific post-processing per capability plan Section 2."""
    if not isinstance(raw_answer, str):
        return _record("", "", skip_reason="non_string_answer")
    if task_type == "3-7":
        return normalize_3_7_amount(raw_answer)
    if task_type in {"3-6", "1-2"}:
        return normalize_choice_extract(raw_answer)
    if task_type == "2-10":
        return normalize_2_10_trigger_order(raw_answer, origin_prompt)
    if task_type == "2-3":
        return normalize_2_3_label_alias(raw_answer)
    return _record(raw_answer, raw_answer)
