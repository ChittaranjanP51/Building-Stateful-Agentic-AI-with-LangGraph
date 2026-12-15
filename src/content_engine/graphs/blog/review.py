"""Checks that compare a translated post with the original draft.

Sections and numbers are compared in plain code, so those checks don't depend on a model.
Changed meaning is the reviewer agent's job, and ``parse_verdict`` reads its answer.
"""

import re
from collections import Counter

_CODE_BLOCK = re.compile(r"^(```|~~~).*?^\1", re.MULTILINE | re.DOTALL)
_SECTION = re.compile(r"^#{2,6} ", re.MULTILINE)
# ``\d`` matches digits in any script. Thousands may be split by a (no-break) space, as in
# French "1 000,5", or by punctuation, as in "1,000.5" and German "1.000,5".
_NUMBER = re.compile(
    r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?(?!\d)"
    r"|\d+(?:[.,\u066b\u066c]\d+)*"  # U+066B and U+066C are the Arabic separators
)


def _normalize(number: str) -> str:
    """Write a number one way: '1,000.5', '1.000,5' and '१,०००.५' all become '1000.5'."""
    groups = ["".join(str(int(digit)) for digit in part) for part in re.split(r"\D", number)]
    if len(groups) > 1 and len(groups[-1]) != 3:  # the last group is a decimal part
        return "".join(groups[:-1]) + "." + groups[-1]
    return "".join(groups)


def _numbers(text: str) -> Counter[str]:
    return Counter(_normalize(number) for number in _NUMBER.findall(text))


def _section_count(markdown: str) -> int:
    return len(_SECTION.findall(_CODE_BLOCK.sub("", markdown)))


def find_mismatches(original: str, translation: str) -> list[str]:
    """Describe sections and numbers of the original that the translation doesn't match."""
    problems = []
    before, after = _section_count(original), _section_count(translation)
    if before != after:
        problems.append(f"Section headings: {before} in the original, {after} in the translation.")

    expected, found = _numbers(original), _numbers(translation)
    # A number that is only in the translation is fine on its own ("two" may become "2").
    if missing := expected - found:
        problem = f"Numbers missing from the translation: {', '.join(missing.elements())}."
        if added := found - expected:
            problem += f" Numbers only in the translation: {', '.join(added.elements())}."
        problems.append(problem)
    return problems


def parse_verdict(answer: str) -> list[str]:
    """Return the problems the reviewer reported, or an empty list for a clear PASS.

    Anything else counts as a problem, so an unclear answer never lets a translation through.
    """
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    verdict = lines[0].strip("*#`.: ").upper() if lines else ""
    if verdict == "PASS":
        return []
    notes = lines[1:] if verdict == "FAIL" else lines
    return [re.sub(r"^[-*•]\s+", "", note) for note in notes] or [
        "The reviewer didn't pass the translation and gave no reason."
    ]
