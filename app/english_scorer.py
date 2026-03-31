"""Language-specific scoring helpers for English responses."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Tuple


ENGLISH_CONNECTORS_BY_LEVEL = {
    "A1": {"and", "but", "because", "so", "then", "or", "when", "if"},
    "A1+": {"also", "after", "before", "later", "again"},
    "A2": {"however", "for example", "first", "next", "finally", "at first", "while"},
    "A2+": {"in addition", "after that", "at the same time", "for this reason", "that is why"},
    "B1": {"therefore", "moreover", "for instance", "in conclusion", "on the other hand", "as a result", "meanwhile", "in fact", "besides"},
    "B1+": {"although", "despite", "provided that", "in contrast", "similarly", "otherwise", "even if", "since"},
    "B2": {"nonetheless", "furthermore", "consequently", "in particular", "as a matter of fact", "in summary", "to illustrate", "whereas", "accordingly", "by contrast", "in other words", "with regard to", "as long as"},
}

ENGLISH_POLITENESS_MARKERS = {
    "please",
    "thank you",
    "thanks",
    "thank you very much",
    "many thanks",
    "kind regards",
    "best regards",
    "regards",
    "sincerely",
    "yours truly",
    "with appreciation",
    "i would like",
    "could you",
    "would you mind",
    "i would appreciate",
    "excuse me",
    "pardon me",
}

ENGLISH_FORMAL_SIGNALS = {
    "in my opinion",
    "from my perspective",
    "it seems that",
    "i would argue",
    "to conclude",
    "in conclusion",
    "moreover",
    "therefore",
    "however",
    "with regard to",
    "in addition",
}

ENGLISH_INFORMAL_MARKERS = {
    "gonna",
    "wanna",
    "gotta",
    "kinda",
    "sorta",
    "u ",
    "lol",
    "omg",
    "thx",
    "pls",
    "cuz",
    "yeah",
    "okey",
    "awesome",
    "super cool",
}

ENGLISH_COMMON_SPELLING_ERRORS = {
    "tireds": "tired",
    "relaxant": "relaxing",
    "meaned": "meant",
    "studing": "studying",
    "becouse": "because",
    "enviroment": "environment",
    "languaje": "language",
    "writting": "writing",
    "freind": "friend",
    "goverment": "government",
    "definately": "definitely",
    "seperate": "separate",
    "occured": "occurred",
    "untill": "until",
    "wich": "which",
    "becaus": "because",
    "recieve": "receive",
    "adress": "address",
    "acommodation": "accommodation",
    "arguement": "argument",
    "begining": "beginning",
    "comming": "coming",
    "enviromental": "environmental",
    "everytime": "every time",
    "finaly": "finally",
    "happend": "happened",
    "immediatly": "immediately",
    "knowlege": "knowledge",
    "neccessary": "necessary",
    "prefered": "preferred",
    "restarant": "restaurant",
    "succesful": "successful",
    "thier": "their",
    "tommorow": "tomorrow",
    "towords": "towards",
    "truely": "truly",
    "wierd": "weird",
    "alot": "a lot",
    "actualy": "actually",
    "eventhough": "even though",
}

ENGLISH_USAGE_ERRORS = {
    "i am agree": "i agree",
    "depends of": "depends on",
    "married with": "married to",
    "discuss about": "discuss",
    "explain me": "explain to me",
    "according to me": "in my opinion",
    "make a photo": "take a photo",
    "do a mistake": "make a mistake",
    "pass an exam": "take an exam",
    "strong rain": "heavy rain",
    "make sport": "do sport",
    "open the light": "turn on the light",
    "close the light": "turn off the light",
    "i have 20 years": "i am 20 years old",
    "i am here since two years": "i have been here for two years",
}

ENGLISH_GRAMMAR_ERROR_PATTERNS = {
    r"\bi\s+am[s]?\b": "Use 'I am', not 'I ams'.",
    r"\bhe\s+are\b": "Use 'he is'.",
    r"\bshe\s+are\b": "Use 'she is'.",
    r"\bthey\s+is\b": "Use 'they are'.",
    r"\byou\s+is\b": "Use 'you are'.",
    r"\bhe\s+have\b": "Use 'he has'.",
    r"\bshe\s+have\b": "Use 'she has'.",
    r"\bpeople\s+is\b": "Use 'people are'.",
    r"\bnews\s+are\b": "Use 'news is'.",
    r"\bi\s+didn['’]t\s+went\b": "Use 'didn't go'.",
    r"\ba\s+[aeiou]\w+": "Check article choice: 'a/an'.",
    r"\ban\s+(?:university|european|one)\b": "Use 'a' before consonant sounds.",
    r"\ba\s+(?:hour|honest|heir)\b": "Use 'an' before silent h.",
    r"\bmore\s+(?:better|easier|worse|faster)\b": "Avoid double comparatives.",
    r"\bmost\s+(?:easiest|best|worst)\b": "Avoid double superlatives.",
}

ENGLISH_COUNTABLE_NOUN_ERRORS = {
    "womans": "women",
    "childs": "children",
    "peoples": "people",
    "advices": "advice",
    "informations": "information",
    "homeworks": "homework",
    "equipments": "equipment",
    "furnitures": "furniture",
    "luggages": "luggage",
    "researches": "research",
    "sceneries": "scenery",
    "staffs": "staff",
    "traffics": "traffic",
}

COMMON_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "and", "or", "but", "not", "no", "yes",
    "i", "you", "he", "she", "it", "we", "they", "what", "which", "who", "where", "when", "why", "how", "this",
    "that", "these", "those", "to", "of", "for", "on", "in", "at", "with", "as", "by", "from", "my", "your",
    "his", "her", "our", "their",
}

LEVEL_ORDER = ["A1-", "A1", "A1+", "A2-", "A2", "A2+", "B1-", "B1", "B1+", "B2-", "B2"]


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _word_pattern(phrase: str) -> str:
    escaped = re.escape(phrase)
    escaped = escaped.replace(r"\ ", r"\s+")
    return rf"(?<!\w){escaped}(?!\w)"


def _count_phrase_hits(text: str, phrases: Iterable[str]) -> int:
    return sum(1 for phrase in phrases if re.search(_word_pattern(phrase), text))


def _collect_phrase_matches(text: str, mapping: Dict[str, str], limit: int = 4) -> Tuple[int, List[str]]:
    count = 0
    issues: List[str] = []
    for wrong, correct in mapping.items():
        if re.search(_word_pattern(wrong), text):
            count += 1
            if len(issues) < limit:
                issues.append(f"Review '{wrong}' -> '{correct}'.")
    return count, issues


def _collect_regex_matches(text: str, mapping: Dict[str, str], limit: int = 4) -> Tuple[int, List[str]]:
    count = 0
    issues: List[str] = []
    for pattern, explanation in mapping.items():
        if re.search(pattern, text):
            count += 1
            if len(issues) < limit:
                issues.append(explanation)
    return count, issues


def _level_index(level: str | None) -> int:
    if not level:
        return LEVEL_ORDER.index("A2")
    return LEVEL_ORDER.index(level) if level in LEVEL_ORDER else LEVEL_ORDER.index("A2")


def _tolerance(level: str | None, *, low: float, high: float) -> float:
    idx = _level_index(level)
    ratio = idx / max(len(LEVEL_ORDER) - 1, 1)
    return low + ((high - low) * ratio)


def analyze_spelling_en(text_lower: str, expected_level: str | None = None) -> Tuple[float, List[str], List[str], Dict[str, float]]:
    """Scores spelling accuracy with CEFR-sensitive tolerance."""
    normalized = _normalize_text(text_lower)
    spelling_count, spelling_issues = _collect_phrase_matches(normalized, ENGLISH_COMMON_SPELLING_ERRORS)
    countable_count, countable_issues = _collect_phrase_matches(normalized, ENGLISH_COUNTABLE_NOUN_ERRORS)
    total_errors = spelling_count + countable_count
    tolerance = _tolerance(expected_level, low=0.07, high=0.03)
    score = max(0.25, min(1.0, 0.97 - (total_errors * tolerance)))
    issues = (spelling_issues + countable_issues)[:4]
    strengths = ["Spelling is generally controlled."] if total_errors == 0 else []
    return score, issues, strengths, {
        "spelling_error_count": float(total_errors),
        "spelling_tolerance": round(tolerance, 4),
    }


def analyze_punctuation_en(response_text: str) -> Tuple[float, List[str], List[str], Dict[str, float]]:
    """Scores punctuation and sentence boundaries."""
    text = (response_text or "").strip()
    issues: List[str] = []
    strengths: List[str] = []
    if not text:
        return 0.2, ["No punctuation provided."], [], {"sentence_count": 0.0}

    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    sentence_count = len(sentences)
    punctuation_marks = len(re.findall(r"[,:;.!?]", text))
    word_count = len(text.split())
    score = 0.9

    if not re.search(r"[.!?]$", text):
        score -= 0.15
        issues.append("The response should end with sentence-final punctuation.")
    else:
        strengths.append("Sentence-final punctuation is present.")

    if sentence_count <= 1 and word_count > 18:
        score -= 0.18
        issues.append("The text needs clearer sentence boundaries.")
    elif sentence_count >= 2:
        strengths.append("The response is split into multiple sentences.")

    if punctuation_marks == 0 and word_count > 8:
        score -= 0.18
        issues.append("Very limited punctuation.")

    if re.search(r"\bi\b", text):
        score -= 0.06
        issues.append("The pronoun 'I' should be capitalized.")

    if re.search(r"[!?]{2,}|\.{3,}", text):
        score -= 0.08
        issues.append("Overuse of expressive punctuation.")

    return max(0.2, min(1.0, score)), issues, strengths, {
        "sentence_count": float(sentence_count),
        "punctuation_marks": float(punctuation_marks),
    }


def score_morphosyntax_en(response_text: str, text_lower: str, expected_level: str | None = None) -> float:
    """Scores English grammar and usage separately from spelling."""
    normalized = _normalize_text(text_lower)
    grammar_count, _ = _collect_regex_matches(normalized, ENGLISH_GRAMMAR_ERROR_PATTERNS)
    usage_count, _ = _collect_phrase_matches(normalized, ENGLISH_USAGE_ERRORS)
    error_weight = (grammar_count * 1.0) + (usage_count * 0.8)
    penalty_unit = _tolerance(expected_level, low=0.075, high=0.11)
    bonus = 0.04 if re.search(r"\b(?:although|however|therefore|because|if|when)\b", normalized) else 0.0
    return max(0.25, min(0.98, 0.92 - (error_weight * penalty_unit) + bonus))


def score_coherence_en(response_text: str, word_count: int, text_lower: str, expected_level: str | None = None) -> float:
    """Scores coherence using connectors, segmentation and progression."""
    normalized = _normalize_text(text_lower)
    connector_hits = _count_phrase_hits(normalized, {
        connector
        for connectors in ENGLISH_CONNECTORS_BY_LEVEL.values()
        for connector in connectors
    })
    expected_connectors = max(1.0, 1.0 + (_level_index(expected_level) / 4.0))
    connector_score = min(0.45, (connector_hits / expected_connectors) * 0.25 + min(connector_hits, 4) * 0.05)

    sentences = [s.strip() for s in re.split(r"[.!?]+", response_text) if s.strip()]
    sentence_count = len(sentences)
    if sentence_count >= 2:
        avg_sent_len = word_count / sentence_count
        sentence_score = 0.28 if 4 <= avg_sent_len <= 24 else 0.2
    else:
        sentence_score = 0.1 if word_count > 14 else 0.18

    progression_markers = _count_phrase_hits(normalized, {"first", "then", "next", "finally", "however", "therefore", "for example"})
    progression_score = min(0.25, 0.1 + (progression_markers * 0.05))
    return min(1.0, connector_score + sentence_score + progression_score)


def score_sociolinguistic_en(text_lower: str, expected_level: str | None = None) -> float:
    """Scores register appropriateness and politeness."""
    normalized = _normalize_text(text_lower)
    words = normalized.split()
    if len(words) < 5:
        return 0.4

    score = 0.65
    politeness_hits = _count_phrase_hits(normalized, ENGLISH_POLITENESS_MARKERS)
    formal_hits = _count_phrase_hits(normalized, ENGLISH_FORMAL_SIGNALS)
    informal_hits = _count_phrase_hits(normalized, ENGLISH_INFORMAL_MARKERS)

    if politeness_hits:
        score += 0.08
    if formal_hits and _level_index(expected_level) >= _level_index("B1"):
        score += min(0.12, formal_hits * 0.04)
    if informal_hits:
        score -= min(0.2, informal_hits * 0.06)

    return max(0.25, min(1.0, score))


def score_lexicon_en(text_lower: str, word_count: int, expected_level: str | None = None) -> float:
    """Scores lexical range while respecting learner level."""
    if word_count < 5:
        return 0.2

    normalized = _normalize_text(text_lower)
    words = re.findall(r"[a-z']+", normalized)
    content_words = [w for w in words if w not in COMMON_WORDS and len(w) > 2]
    if not content_words:
        return 0.25

    diversity = len(set(content_words)) / len(content_words)
    repetition_penalty = 0.08 if len(content_words) >= 8 and diversity < 0.35 else 0.0
    advanced_hits = _count_phrase_hits(
        normalized,
        ENGLISH_CONNECTORS_BY_LEVEL["B1"] | ENGLISH_CONNECTORS_BY_LEVEL["B1+"] | ENGLISH_CONNECTORS_BY_LEVEL["B2"],
    )
    expected_floor = 0.38 if _level_index(expected_level) <= _level_index("A2") else 0.5

    if diversity >= 0.72:
        score = 0.84
    elif diversity >= expected_floor:
        score = 0.68
    elif diversity >= 0.3:
        score = 0.52
    else:
        score = 0.34

    score += min(0.1, advanced_hits * 0.03)
    score -= repetition_penalty
    return max(0.2, min(1.0, score))
