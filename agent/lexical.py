"""Deterministic lexical guards used by the Verifier.

Groundedness guard: a draft fails if it contains a *salient term* - a number or
a capitalised word that isn't a common English word - that appears in neither
the evidence nor the question. Emails and URLs are checked as whole strings:
"riley.demo@example.com" is invented even when "riley" and "demo" are both in
the record. This is a cheap, model-independent check for the most damaging
hallucinations (made-up names, dates, quantities, contact details).

Completeness guard: a question with N fact-seeking parts ("Which city ..., and
which river ...?") needs at least N distinct *fact terms* in the answer -
salient phrases ("Ottawa", "Ottawa River") or values copied from API records -
that aren't already in the question. "Why"/"how" parts ask for explanations,
not names or numbers, so they don't count. It's a lower bound that catches
half-answers like "Paris"; it cannot prove every part is answered.

Superlative guard: a question asking for "the highest mountain on Mars" needs an
evidence item the answer rests on that states the superlative outright ("is the
highest", not "one of the largest" or "second-highest") and names the question's
subject (Mars). Without it, "Olympus Mons" passes the groundedness guard because
the name is in the evidence, though nothing says it is the highest mountain. A
superlative scoped to another place doesn't count either: "the highest mountain
in Kenya" doesn't answer a question about the highest mountain in Africa, even
when the same sentence goes on to name Africa.

Subject guard: the facts an answer adds have to come from an evidence item that
mentions what the question is about. "How many moons does Venus have?" answered
"Venus has no moons" passes the groundedness guard (every word is in the
evidence) though the "no moons" is Mercury's; "In what year was user 2 born?"
answered "1847" takes Bell's birth year. A question part's subjects are its
names and numbers ("Venus", "Atlantic Ocean", "1610") and the API records it
names ("user 2", "order 1001"). An item that mentions any one of them anchors
the part; at least one word the answer adds, beyond the question's own words,
has to be in an anchored item. Parts with no subject ("which river is that city
on?") aren't checked.

All are lexical, not semantic: they cannot tell "Paris is the capital of
Japan" is wrong when both words occur in the evidence. That's the LLM
verifier's job.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
import unicodedata

# Capitalised words that carry no factual claim on their own (sentence starters,
# discourse words, units). Kept short on purpose: a false FAIL costs a retry,
# a missing entry here never lets a hallucinated name or number through.
COMMON_WORDS = frozenset(
    """
    a about according after also although an and answer any are as at based be because both but by
    can celsius currently degrees did do does during evidence fahrenheit for from has have he her his
    however i if in is it its no not now of on one or our right she so some source sources than that
    the their then there these they this those to today two unfortunately was we were what when where
    which while who why with yes you
    """.split()
)

# ", and which river ..." / " and in what year ..." starts a new question part.
_PART_SPLIT = re.compile(
    r",?\s+and\s+(?=(?:which|what|who|whom|whose|when|where|why|how|in what|in which|near which|at what|on what)\b)",
    re.IGNORECASE,
)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
# A unit written against its number ("31°C" folds to "31C", "8,849m") is two tokens:
# the number has to be in the evidence, the unit letter isn't a name.
_NUMBER_UNIT = re.compile(r"(?<=\d)(?=[A-Za-z])")
_ORDINAL = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_EXPLANATION_PART = re.compile(r"(?:why|how)\b(?!\s+(?:many|much|far|long|tall|old|big|deep|high)\b)", re.IGNORECASE)
_IDENTIFIER = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+|https?://[^\s,;)\]]+", re.IGNORECASE)
_TOKEN = re.compile(r"[A-Za-z0-9]+")
_WORD_AND_SEP = re.compile(r"([A-Za-z0-9]+)([^A-Za-z0-9]*)")

# Superlatives of degree, grouped with the synonyms that state the same thing
# ("tallest mountain" is answered by "highest mountain"). Ordinals ("first", "last")
# and "most"/"least" are left out: they are as often plain words as superlatives.
_SUPERLATIVE_GROUPS = (
    "highest tallest", "largest biggest", "closest nearest", "farthest furthest", "smallest",
    "lowest", "longest", "shortest", "deepest", "widest", "oldest", "youngest", "earliest",
    "hottest", "coldest", "heaviest", "lightest", "fastest", "slowest", "brightest", "greatest",
)
SUPERLATIVES = {word: frozenset(group.split()) for group in _SUPERLATIVE_GROUPS for word in group.split()}
# Text right before a superlative that makes it not a claim of being *the* most:
# "one of the largest", "among the oldest", "second-highest", "2nd largest".
_HEDGED = re.compile(
    r"(?:\b(?:one|some|any|several|two|three|few) of the|\bamong the"
    r"|\b(?:second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th)))[\s-]*$"
)
# The scope a superlative is stated in: "the highest mountain in Kenya", "the largest
# planet in the Solar System". The clause ends at punctuation or a new clause.
_CLAUSE_END = re.compile(r"[,;.:!?]|\s(?:and|but|after|before|while|which|who|whereas)\s")
_SCOPE = re.compile(r"\b(?:in|on|of|within|across)\s+(?:the\s+)?((?:[A-Z][A-Za-z0-9']*\s*)+)")
# ... or by a possessive right before it: "Kenya's highest mountain", "Japan's four largest islands".
_POSSESSIVE_SCOPE = re.compile(
    r"\b([A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)*)'s\s+(?:(?:two|three|four|five|six|seven|eight|nine|ten|\d+)\s+)?$"
)
# ... or by a possessive pronoun: "Its deepest known point is the Challenger Deep". The
# pronoun points back to what the text is about, and a source only counts when it
# names the question's subject, so the superlative is about that subject.
_PRONOUN_SCOPE = re.compile(r"\b(?:its|their)\s+(?:(?:two|three|four|five|six|seven|eight|nine|ten|\d+)\s+)?$", re.IGNORECASE)


def fold(text: str) -> str:
    """Strip accents (a curly apostrophe becomes '), drop ordinal suffixes (17th -> 17), split units from numbers
    (31°C -> 31 C) and join digit groups (8,849 -> 8849)."""
    text = unicodedata.normalize("NFKD", text.replace("\u2019", "'")).encode("ascii", "ignore").decode()
    text = _ORDINAL.sub(r"\1", text)
    text = _NUMBER_UNIT.sub(" ", text)
    return _THOUSANDS.sub("", text)


def tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN.findall(fold(text))}


def _is_salient(tok: str) -> bool:
    return any(ch.isdigit() for ch in tok) or (tok[0].isupper() and len(tok) > 1 and tok.lower() not in COMMON_WORDS)


def salient_terms(text: str) -> list[str]:
    """Numbers and capitalised non-common words, in order of first appearance."""
    return list(dict.fromkeys(tok for tok in _TOKEN.findall(fold(text)) if _is_salient(tok)))


def salient_phrases(text: str) -> list[str]:
    """Runs of salient words separated only by spaces: "Alexander Graham Bell", "Ottawa River"."""
    phrases: list[str] = []
    run: list[str] = []
    for word, sep in _WORD_AND_SEP.findall(fold(text)):
        if _is_salient(word):
            run.append(word)
            if sep and not sep.strip():
                continue
        if run:
            phrases.append(" ".join(run))
            run = []
    if run:
        phrases.append(" ".join(run))
    return list(dict.fromkeys(phrases))


def identifiers(text: str) -> list[str]:
    """Email addresses and URLs in `text`, lowercased, without trailing punctuation."""
    return list(dict.fromkeys(m.rstrip(".").lower() for m in _IDENTIFIER.findall(text)))


def unsupported_terms(answer: str, evidence: str, question: str = "") -> list[str]:
    """Salient terms and identifiers of `answer` found in neither `evidence` nor `question`."""
    allowed = tokens(evidence) | tokens(question)
    source_text = f"{evidence} {question}".lower()
    words = [t for t in salient_terms(_IDENTIFIER.sub(" ", answer)) if t.lower() not in allowed]
    return words + [i for i in identifiers(answer) if i not in source_text]


def question_parts(question: str) -> list[str]:
    """Split a compound question into its parts; a simple question is one part."""
    return [part.strip(" ?") for part in _PART_SPLIT.split(question) if part.strip(" ?")]


def fact_seeking_parts(parts: Sequence[str]) -> list[str]:
    """Parts that ask for a name, number or value (not a "why"/"how" explanation)."""
    return [p for p in parts if not _EXPLANATION_PART.match(p)]


def stated_superlatives(text: str) -> set[str]:
    """Superlatives `text` states outright: "the highest mountain" counts,
    "one of the largest volcanoes" and "the second-largest planet" don't."""
    lowered = text.lower()
    return {
        m.group()
        for m in re.finditer(r"[a-z]+", lowered)
        if m.group() in SUPERLATIVES and not _HEDGED.search(lowered[: m.start()])
    }


def _superlatives_in_scope(text: str, subject: set[str]) -> set[str]:
    """Superlatives `text` states outright whose stated scope, if it names one,
    includes a subject term: with subject {"africa"}, "the highest mountain in
    Kenya" and "Kenya's highest mountain" don't count, "the highest mountain in Africa" and "the highest
    mountain" do. With no subject, any outright superlative counts."""
    folded = fold(text)
    lowered = folded.lower()
    found: set[str] = set()
    for m in re.finditer(r"[a-z]+", lowered):
        word = m.group()
        if word not in SUPERLATIVES or _HEDGED.search(lowered[: m.start()]):
            continue
        if _PRONOUN_SCOPE.search(folded[: m.start()]):
            found.add(word)
            continue
        rest = folded[m.end():]
        end = _CLAUSE_END.search(rest)
        clause = rest[: end.start()] if end else rest
        scope = {t.lower() for match in _SCOPE.finditer(clause) for t in salient_terms(match.group(1))}
        if owner := _POSSESSIVE_SCOPE.search(folded[: m.start()]):
            scope |= {t.lower() for t in salient_terms(owner.group(1))}
        if not scope or not subject or scope & subject:
            found.add(word)
    return found


def unsupported_superlatives(question: str, source_texts: Sequence[str]) -> list[str]:
    """Superlatives the question asks for that no single source text both states
    outright (or by a synonym) and ties to the question part's subject: its names
    and numbers, e.g. "Mars" in "What is the highest mountain on Mars?". A
    superlative scoped to something else ("highest mountain in Kenya") doesn't
    tie to the subject, even if the source names it elsewhere."""
    missing: list[str] = []
    for part in question_parts(question):
        asked = stated_superlatives(part)
        if not asked:
            continue
        # Lowercase the first letter: "How"/"Near" are capitalised only as sentence starters.
        subject = {t.lower() for t in salient_terms(part[:1].lower() + part[1:])}
        sources = [text for text in source_texts if subject <= tokens(text)]
        stated = set().union(*(_superlatives_in_scope(text, subject) for text in sources)) if sources else set()
        missing += [word for word in sorted(asked) if not SUPERLATIVES[word] & stated and word not in missing]
    return missing


def answer_fact_terms(answer: str, question: str, api_values: Sequence[str] = ()) -> list[str]:
    """Distinct fact-stating terms in `answer` that aren't in the question:
    salient phrases with a new word, plus API record values copied into the answer."""
    asked = tokens(question)
    facts = [ph for ph in salient_phrases(answer) if tokens(ph) - asked]
    covered = set().union(*(tokens(f) for f in facts)) if facts else set()
    answer_tokens = tokens(answer)
    for value in api_values:
        value_tokens = tokens(value) - asked
        if value_tokens and value_tokens <= answer_tokens and not value_tokens & covered:
            facts.append(value)
            covered |= value_tokens
    return facts


# "user 2", "order 1001": API records a question part is about, matched by endpoint.
_RECORD_REF = re.compile(r"\b(user|order)\s+(\d+)\b", re.IGNORECASE)
_RECORD_ENDPOINTS = {"user": ("users",), "order": ("orders", "tracking")}
_API_SOURCE = re.compile(r"^api:/(\w+)/(\d+)$")
# Words an answer adds that say nothing about its subject ("It is called ...").
_FILLER = frozenset("called named known located made become became been being s".split())
# In "how many" parts, "no moons" or "zero" is the fact, not filler.
_COUNT_PART = re.compile(r"\bhow\s+many\b", re.IGNORECASE)
_NONE_WORDS = frozenset({"no", "none", "zero"})


def _part_subjects(part: str) -> tuple[list[set[str]], set[tuple[str, str]]]:
    """Named subjects of a question part (as token sets) and the API records it names."""
    records = {(kind.lower(), num) for kind, num in _RECORD_REF.findall(part)}
    rest = _RECORD_REF.sub(" ", part)
    # Lowercase the first letter: "How"/"According" are capitalised only as sentence starters.
    names = [tokens(ph) for ph in salient_phrases(rest[:1].lower() + rest[1:])]
    return [n for n in names if n], records


def _mentions(source_id: str, text: str, names: list[set[str]], records: set[tuple[str, str]]) -> bool:
    if m := _API_SOURCE.match(source_id):
        resource, num = m.groups()
        if any(num == n and resource in _RECORD_ENDPOINTS[kind] for kind, n in records):
            return True
    text_tokens = tokens(text)
    return any(name <= text_tokens for name in names)


def unanchored_parts(question: str, answer: str, items: Sequence[tuple[str, str]]) -> list[str]:
    """Question parts with a subject where nothing the answer adds comes from an
    evidence item mentioning that subject. `items` are (source_id, text) pairs."""
    added = tokens(answer) - tokens(question) - _FILLER
    missing: list[str] = []
    for part in question_parts(question):
        names, records = _part_subjects(part)
        if not names and not records:
            continue
        words = added - COMMON_WORDS
        if _COUNT_PART.search(part):
            words |= added & _NONE_WORDS
        if not words:
            continue
        anchored = [text for source_id, text in items if _mentions(source_id, text, names, records)]
        if not any(words & tokens(text) for text in anchored):
            missing.append(part)
    return missing


def part_subject_label(part: str) -> str:
    """The subjects of a question part, for verifier feedback: "Venus", "user 2"."""
    names, records = _part_subjects(part)
    labels = [f"{kind} {num}" for kind, num in sorted(records)]
    rest = _RECORD_REF.sub(" ", part)
    labels += salient_phrases(rest[:1].lower() + rest[1:])
    return ", ".join(labels)
