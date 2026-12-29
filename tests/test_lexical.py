"""The Verifier's deterministic guards."""

from __future__ import annotations

import pytest

from agent.lexical import (
    answer_fact_terms,
    fact_seeking_parts,
    question_parts,
    salient_phrases,
    salient_terms,
    stated_superlatives,
    unanchored_parts,
    unsupported_superlatives,
    unsupported_terms,
)

EVIDENCE = (
    "Mount Everest is the highest mountain on Earth. Its summit is about 8,849 metres above sea level. "
    "Edmund Hillary and Tenzing Norgay made the first confirmed ascent to the summit in 1953."
)


@pytest.mark.parametrize(
    "answer",
    [
        "Edmund Hillary and Tenzing Norgay.",
        "They reached the summit in 1953.",
        "The summit is 8849 metres high.",  # digit grouping normalised
        "Everest is about 8,849 metres.",
        "Its summit is about 8,849m above sea level.",  # unit written against the number
    ],
)
def test_grounded_answers_pass(answer):
    assert unsupported_terms(answer, EVIDENCE) == []


@pytest.mark.parametrize(
    ("answer", "invented"),
    [
        ("George Mallory reached the summit.", ["George", "Mallory"]),
        ("The first ascent was in 1924.", ["1924"]),
        ("Everest is 8,850 metres high.", ["8850"]),
    ],
)
def test_invented_names_and_numbers_are_caught(answer, invented):
    assert unsupported_terms(answer, EVIDENCE) == invented


def test_terms_from_the_question_are_allowed():
    assert unsupported_terms("Kilimanjaro is not mentioned.", EVIDENCE, "Is Kilimanjaro taller?") == []


USER_RECORD = '{"id": 3, "name": "Riley Demo", "city": "Ottawa", "member_since": 2020}'
USER_QUESTION = "Which city does user 3 live in, and what is their email address?"


@pytest.mark.parametrize(
    ("answer", "invented"),
    [
        # lowercase, and every word of it ("riley", "demo") is in the record: only a
        # whole-string check catches it
        ("Ottawa; riley.demo@example.com.", ["riley.demo@example.com"]),
        ("User 3 lives in Ottawa; their email address is Riley.Demo@Example.com", ["riley.demo@example.com"]),
        ("Ottawa; see https://example.com/users/3.", ["https://example.com/users/3"]),
    ],
)
def test_invented_emails_and_urls_are_caught(answer, invented):
    assert unsupported_terms(answer, USER_RECORD, USER_QUESTION) == invented


def test_emails_and_urls_present_in_the_evidence_pass():
    evidence = '{"id": 7, "email": "help@demo.example", "site": "https://demo.example/help"}'
    answer = "You can write to help@demo.example or visit https://demo.example/help."
    assert unsupported_terms(answer, evidence) == []


WEATHER_RECORD = '{"city": "Cairo", "condition": "clear", "temperature_c": 31}'


@pytest.mark.parametrize("answer", ["It is 31°C in Cairo.", "It is 31 °C.", "31℃ and clear.", "31C"])
def test_a_unit_against_a_grounded_number_passes(answer):
    """held-out ho-api-01: "31°C" folded to the token "31C", which the record doesn't contain."""
    assert unsupported_terms(answer, WEATHER_RECORD) == []


def test_a_unit_does_not_hide_an_invented_number():
    assert unsupported_terms("It is 32°C in Cairo.", WEATHER_RECORD) == ["32"]


def test_accents_are_folded():
    assert unsupported_terms("Brasília.", "Brasilia became the capital in 1960.") == []


def test_salient_terms_skip_sentence_starters():
    assert salient_terms("The answer is Ottawa. However, it is cold.") == ["Ottawa"]


def test_salient_phrases_group_adjacent_names():
    assert salient_phrases("Alexander Graham Bell, in 1876; the Ottawa River.") == [
        "Alexander Graham Bell",
        "1876",
        "Ottawa River",
    ]


@pytest.mark.parametrize(
    ("question", "parts"),
    [
        ("What is the capital of Canada?", 1),
        ("In which city do the White Nile and the Blue Nile meet?", 1),
        ("Which city does user 3 live in, and which river is that city on?", 2),
        ("Who was granted the patent, and in what year?", 2),
    ],
)
def test_question_parts(question, parts):
    assert len(question_parts(question)) == parts


def test_explanation_parts_do_not_need_a_fact_term():
    parts = question_parts("Why is Mars red, and how many moons does it have?")
    assert fact_seeking_parts(parts) == ["how many moons does it have"]


def test_answer_fact_terms_count_distinct_new_facts():
    question = "Which city is order 1001 in, and which river flows through that city?"
    assert answer_fact_terms("Paris.", question) == ["Paris"]
    assert answer_fact_terms("Order 1001 is in Paris; the river Seine.", question) == ["Paris", "Seine"]
    # a lowercase API value copied into the answer counts as a fact
    assert answer_fact_terms("It is sunny; Japan.", "What is the weather, and which country?", ["sunny"]) == [
        "Japan",
        "sunny",
    ]


# --- superlative guard: sentences taken from the corpus ------------------------------------

MARS = (
    "Mars has two small moons, Phobos and Deimos. "
    "Olympus Mons on Mars is one of the largest volcanoes in the Solar System."
)
EVEREST_DOC = "Mount Everest is the highest mountain on Earth above sea level."
SATURN = "Saturn is the second-largest planet in the Solar System. Titan, the largest moon of Saturn, has a thick atmosphere."
JUPITER = "Jupiter is the fifth planet from the Sun and the largest planet in the Solar System."


@pytest.mark.parametrize(
    ("text", "stated"),
    [
        (EVEREST_DOC, {"highest"}),
        (MARS, set()),  # "one of the largest"
        ("Mount Kenya is the second-highest mountain in Africa.", set()),
        ("It is among the oldest cities and the 2nd largest port.", set()),
        (SATURN, {"largest"}),  # "second-largest planet" doesn't count, "the largest moon" does
    ],
)
def test_stated_superlatives_ignore_hedges(text, stated):
    assert stated_superlatives(text) == stated


def test_superlative_the_answer_source_never_states_is_unsupported():
    """golden none-07: planet-mars names Olympus Mons but never says it is the highest mountain."""
    assert unsupported_superlatives("What is the highest mountain on Mars?", [MARS]) == ["highest"]


def test_superlative_stated_about_another_subject_is_unsupported():
    # "highest" is stated, but about Earth: Everest can't answer a question about Mars
    assert unsupported_superlatives("What is the highest mountain on Mars?", [EVEREST_DOC, MARS]) == ["highest"]


@pytest.mark.parametrize(
    ("question", "sources"),
    [
        ("What is the highest mountain on Earth?", [EVEREST_DOC]),
        ("What is the tallest mountain on Earth?", [EVEREST_DOC]),  # synonym
        ("Which planet is the largest in the Solar System?", [JUPITER]),
        ("How large is the largest moon of Saturn?", [SATURN]),  # "How" is not a subject
        (
            "Which city does user 1 live in, and what is the largest planet in the Solar System?",
            ['{"id": 1, "city": "Paris"}', JUPITER],
        ),
        ("Is Olympus Mons one of the largest volcanoes?", [MARS]),  # the question itself hedges
        ("What is the capital of Canada?", []),  # no superlative asked
    ],
)
def test_supported_or_unasked_superlatives_pass(question, sources):
    assert unsupported_superlatives(question, sources) == []


KENYA = (
    "Nairobi is the capital of Kenya. Kenya lies on the equator in East Africa. Mount Kenya is the "
    "highest mountain in Kenya and the second-highest mountain in Africa, after Kilimanjaro."
)
FUJI = "Mount Fuji, at 3,776 metres, is the highest mountain in Japan."


def test_superlative_scoped_to_another_place_is_unsupported():
    """capital-kenya names Africa, but its "highest" is about Kenya and its Africa claim is "second-highest"."""
    assert unsupported_superlatives("What is the highest mountain in Africa?", [KENYA]) == ["highest"]


@pytest.mark.parametrize(
    ("question", "sources"),
    [
        ("What is the highest mountain in Kenya?", [KENYA]),
        ("What is the highest mountain in Japan?", [FUJI]),
        ("What is the highest mountain?", [EVEREST_DOC]),  # no subject: any outright superlative counts
        ("What are the four largest islands of Japan?", ["Japan's four largest islands are Honshu, Hokkaido, Kyushu and Shikoku."]),
        ("What is the largest ocean on Earth?", ["Earth\u2019s largest ocean is the Pacific."]),  # curly apostrophe
    ],
)
def test_superlative_in_the_subject_scope_passes(question, sources):
    assert unsupported_superlatives(question, sources) == []


def test_superlative_scoped_by_a_possessive_to_another_place_is_unsupported():
    source = "Kenya's highest mountain is Mount Kenya, in East Africa."
    assert unsupported_superlatives("What is the highest mountain in Africa?", [source]) == ["highest"]


def test_second_largest_does_not_answer_largest():
    assert unsupported_superlatives("Which planet is the largest in the Solar System?", [SATURN.split(". ")[0]]) == [
        "largest"
    ]


MERCURY = ("planet-mercury", "Mercury is the planet closest to the Sun. It has no moons.")
VENUS = ("planet-venus", "Venus is the second planet from the Sun and the hottest planet in the Solar System.")
TELEPHONE = ("invention-telephone", "Bell was born in Edinburgh, Scotland, in 1847.")
USER_2 = ("api:/users/2", '{"id": 2, "name": "Sam Demo", "city": "Tokyo", "member_since": 2021}')
AIRPLANE = ("invention-airplane", "Orville and Wilbur Wright made the first controlled flight in 1903.")
FRANCE = ("capital-france", "Paris is the capital of France. The Eiffel Tower was completed in 1889.")
USER_1 = ("api:/users/1", '{"id": 1, "name": "Alex Demo", "city": "Paris", "member_since": 2019}')
TRACKING = ("api:/tracking/1001", '{"order_id": 1001, "current_city": "Paris", "status": "in transit"}')


@pytest.mark.parametrize(
    ("question", "answer", "items"),
    [
        ("How many moons does Venus have?", "Venus has no moons.", [VENUS, MERCURY]),  # Mercury's "no moons"
        ("In what year was user 2 born?", "1847.", [USER_2, TELEPHONE]),  # Bell's birth year
        ("Who made the first airplane flight across the Atlantic Ocean?", "Orville and Wilbur Wright.", [AIRPLANE]),
    ],
)
def test_facts_from_evidence_about_another_subject_are_unanchored(question, answer, items):
    assert unanchored_parts(question, answer, items) == [question.rstrip("?")]


@pytest.mark.parametrize(
    ("question", "answer", "items"),
    [
        ("How many moons does Mercury have?", "Mercury has no moons.", [VENUS, MERCURY]),
        ("Which city does user 1 live in, and in what year was the Eiffel Tower in that city completed?",
         "User 1 lives in Paris; the Eiffel Tower was completed in 1889.", [USER_1, FRANCE]),
        ("According to its tracking, which city is order 1001 in right now?", "It is in Paris.", [TRACKING]),
        ("Which river is that city on?", "The Seine.", [FRANCE]),  # no subject: not checked
        ("What is the capital of France?", "Paris.", [FRANCE]),
    ],
)
def test_facts_from_evidence_about_the_subject_are_anchored(question, answer, items):
    assert unanchored_parts(question, answer, items) == []


def test_any_one_subject_anchors_a_part():
    """"English" isn't in a text that says "England"; "Edison" is, and anchors the part."""
    bulb = ("invention-light-bulb", "In 1879 Thomas Edison demonstrated a bulb. Joseph Swan in England developed lamps too.")
    question = "Which English inventor developed a lamp at the same time as Edison?"
    assert unanchored_parts(question, "Joseph Swan.", [bulb]) == []


def test_a_possessive_pronoun_scopes_a_superlative_to_the_text_subject():
    """dev ho-rag-08: "Its deepest known point" is the Pacific's, though "in the Mariana Trench" follows."""
    pacific = (
        "The Pacific Ocean is the largest and deepest of Earth's oceans. Its deepest known point is the "
        "Challenger Deep in the Mariana Trench, nearly 11 kilometres below sea level."
    )
    assert unsupported_superlatives("What is the deepest known point of the Pacific Ocean called?", [pacific]) == []
