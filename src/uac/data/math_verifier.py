"""Dependency-free exact normalization for supported short-answer tasks."""

from fractions import Fraction
import re
import unicodedata

_BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
_NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*/\s*[+-]?\d+)?")
_OPTION = re.compile(r"\(?\s*([A-D])\s*\)?[.)]?", re.IGNORECASE)


def _group(text, start):
    depth = 1
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == "\\" and text[index + 1:index + 2] in ("{", "}"):
            index += 2
            continue
        depth += (char == "{") - (char == "}")
        if not depth:
            return text[start + 1:index], index + 1
        index += 1
    return None, start


def extract_boxed_answer(text):
    """Return the last complete boxed answer, or the last explicit option/number."""
    answer, previous_end = None, 0
    for match in _BOX.finditer(text):
        if match.start() < previous_end:
            continue
        item, end = _group(text, match.end() - 1)
        if item is not None and item.strip():
            answer, previous_end = item.strip(), end
    if answer is not None:
        return answer
    explicit = re.findall(
        r"(?:final\s+answer|answer|option|choice)\s*(?:(?:is|:|=)\s*)*\(?([A-D])\)?(?!\w)",
        text, flags=re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].upper()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and _OPTION.fullmatch(lines[-1]):
        return _OPTION.fullmatch(lines[-1])[1].upper()
    numbers = _NUMBER.findall(text)
    return numbers[-1] if numbers else None


def _unwrap(text):
    pattern = re.compile(r"\\(text|mathrm|mathbf|operatorname|boxed|fbox|[dt]?frac)\s*\{")
    match = pattern.search(text)
    while match:
        body, end = _group(text, match.end() - 1)
        if body is None:
            break
        if match[1].endswith("frac"):
            following = len(text) - len(text[end:].lstrip())
            if text[following:following + 1] != "{":
                break
            denominator, end = _group(text, following)
            if denominator is None:
                break
            body = f"({_unwrap(body)})/({_unwrap(denominator)})"
        text = text[:match.start()] + body + text[end:]
        match = pattern.search(text)
    return text


def _normalize(answer):
    text = unicodedata.normalize("NFKC", answer).replace("−", "-")
    text = re.sub(r"\\(?:left|right|displaystyle|quad|qquad)\b|\\[,;:! ]|\\[()\[\]]", "", text)
    text = _unwrap(text)
    return re.sub(r"\s+|\$|(?<=\d),(?=\d{3}(?:\D|$))", "", text).strip(".").casefold()


def _number(text):
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        for index, char in enumerate(text):
            depth += (char == "(") - (char == ")")
            if depth == 0:
                break
        if index != len(text) - 1:
            break
        text = text[1:-1]
    depth = 0
    for index, char in enumerate(text):
        depth += (char == "(") - (char == ")")
        if char == "/" and depth == 0:
            numerator, denominator = _number(text[:index]), _number(text[index + 1:])
            return numerator / denominator if numerator is not None and denominator else None
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", text):
        return Fraction(text)
    return None


def is_answer_correct(pred, gold, benchmark="MATH-500"):
    """Compare extracted drafts and short gold answers under the benchmark rules."""
    if pred is None or gold is None:
        return False
    pred, gold = _normalize(str(pred)), _normalize(str(gold))
    if not pred or not gold:
        return False
    if benchmark.upper().startswith("GPQA"):
        p, g = _OPTION.fullmatch(pred), _OPTION.fullmatch(gold)
        return bool(p and g and p[1] == g[1])
    p, g = _number(pred), _number(gold)
    if benchmark.upper().startswith("AIME"):
        return bool(p is not None and g is not None and p == g and p.denominator == 1 and 0 <= p <= 999)
    return pred == gold or (p is not None and g is not None and p == g)
