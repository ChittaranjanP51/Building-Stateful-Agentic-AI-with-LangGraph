"""Checks that compare a translated post with the original draft.

Structure, numbers, links and code are compared in plain code, so those checks don't depend
on a model. A dropped or added "not" is found by comparing the draft with a translation back
into English. Changed meaning is the reviewer agent's job, and ``parse_verdict`` reads its
answer.
"""

import re
from collections import Counter

_CODE_BLOCK = re.compile(r"^(```|~~~).*?^\1", re.MULTILINE | re.DOTALL)
_SECTION = re.compile(r"^#{2,6} ", re.MULTILINE)
_LIST_ITEM = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+\S", re.MULTILINE)
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_URL = re.compile(r"https?://[^\s<>()\[\]`\"']+")
# ``\d`` matches digits in any script. Thousands may be split by a (no-break) space, as in
# French "1 000,5", or by punctuation, as in "1,000.5" and German "1.000,5".
_NUMBER = re.compile(
    r"\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?(?!\d)"
    r"|\d+(?:[.,٫٬]\d+)*"  # U+066B and U+066C are the Arabic separators
)
# Rewording keeps the count: "never" is "not ever", "cannot" is "can't", "without" is "with no".
_NEGATION = re.compile(
    r"\b(?:not|no|never|none|nothing|nobody|nowhere|neither|nor|without|cannot)\b|n['’]t\b",
    re.IGNORECASE,
)


def _prose(markdown: str) -> str:
    """The text outside fenced code blocks."""
    return _CODE_BLOCK.sub("", markdown)


def _normalize(number: str) -> str:
    """Write a number one way: '1,000.5', '1.000,5' and '१,०००.५' all become '1000.5'."""
    groups = ["".join(str(int(digit)) for digit in part) for part in re.split(r"\D", number)]
    if len(groups) > 1 and len(groups[-1]) != 3:  # the last group is a decimal part
        return "".join(groups[:-1]) + "." + groups[-1]
    return "".join(groups)


def _numbers(text: str) -> Counter[str]:
    return Counter(_normalize(number) for number in _NUMBER.findall(text))


def _links(text: str) -> Counter[str]:
    return Counter(url.rstrip(".,;:!?") for url in _URL.findall(text))


def _inline_code(markdown: str) -> Counter[str]:
    return Counter(f"`{code}`" for code in _INLINE_CODE.findall(_prose(markdown)))


def _missing(name: str, expected: Counter[str], found: Counter[str]) -> list[str]:
    """Report what the translation lost. Something only in the translation is fine on its own
    ("two" may become "2"), so it is named only next to something that went missing."""
    if not (missing := expected - found):
        return []
    problem = f"{name} missing from the translation: {', '.join(missing.elements())}."
    if added := found - expected:
        problem += f" {name} only in the translation: {', '.join(added.elements())}."
    return [problem]


def find_mismatches(original: str, translation: str) -> list[str]:
    """Describe what the translation doesn't keep: structure, numbers, links and code."""
    problems = []
    counts = {
        "Section headings": lambda text: len(_SECTION.findall(_prose(text))),
        "List items": lambda text: len(_LIST_ITEM.findall(_prose(text))),
        "Code blocks": lambda text: len(_CODE_BLOCK.findall(text)),
    }
    for name, count in counts.items():
        before, after = count(original), count(translation)
        if before != after:
            problems.append(f"{name}: {before} in the original, {after} in the translation.")

    problems += _missing("Numbers", _numbers(original), _numbers(translation))
    problems += _missing("Links", _links(original), _links(translation))
    problems += _missing("Inline code", _inline_code(original), _inline_code(translation))
    return problems


def _paragraphs(markdown: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n\s*\n", _prose(markdown)) if part.strip()]


def _opening(paragraph: str, words: int = 6) -> str:
    """The first words of a paragraph, without Markdown, to say which one a note is about."""
    plain = re.sub(r"^[\s#>+-]+", "", re.sub(r"[*_`]", "", paragraph)).split()
    return " ".join(plain[:words]) + ("…" if len(plain) > words else "")


def find_negation_changes(original: str, back_translation: str) -> list[str]:
    """Compare "not", "never", "no" and similar words in the draft and the back-translation.

    Both texts are English, so a "not" the translation dropped or added changes the count.
    When the paragraphs line up, each note quotes the start of the paragraph it is about.
    """
    before, after = _paragraphs(original), _paragraphs(back_translation)
    aligned = len(before) == len(after)
    if not aligned:
        before, after = [_prose(original)], [_prose(back_translation)]
    problems = []
    for draft, back in zip(before, after, strict=True):
        expected, found = len(_NEGATION.findall(draft)), len(_NEGATION.findall(back))
        if expected != found:
            where = f' in "{_opening(draft)}"' if aligned else ""
            problems.append(
                f'Negations ("not", "never", "no" ...){where}: {expected} in the original, '
                f"{found} in the back-translation."
            )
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
