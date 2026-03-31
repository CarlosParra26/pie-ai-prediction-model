"""Language-specific scoring helpers for French responses."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Tuple


FRENCH_CONNECTORS_BY_LEVEL = {
    "A1": {"et", "mais", "parce que", "alors", "ou", "quand", "puis"},
    "A1+": {"aussi", "car", "après", "avant"},
    "A2": {"cependant", "ensuite", "d'abord", "par exemple", "enfin", "pendant que"},
    "A2+": {"auparavant", "finalement", "après cela", "en même temps", "c'est pourquoi", "à la fin"},
    "B1": {"en effet", "donc", "toutefois", "de plus", "par contre", "d'ailleurs", "ainsi", "en revanche", "par conséquent", "en fait"},
    "B1+": {"bien que", "pourvu que", "tandis que", "même si", "autrement", "quant à", "de la même manière"},
    "B2": {"néanmoins", "notamment", "en outre", "en somme", "autrement dit", "au contraire", "dans la mesure où", "afin que", "alors que", "de ce fait", "à titre d'exemple"},
}

FRENCH_POLITENESS_MARKERS = {
    "s'il vous plaît",
    "s'il te plaît",
    "merci",
    "merci beaucoup",
    "je vous remercie",
    "veuillez",
    "je voudrais",
    "pourriez-vous",
    "auriez-vous l'amabilité",
    "excusez-moi",
    "pardon",
    "cordialement",
    "bien cordialement",
    "sincères salutations",
    "bien à vous",
    "je vous prie d'agréer",
}

FRENCH_FORMAL_SIGNALS = {
    "je considère",
    "en ce qui concerne",
    "de plus",
    "en effet",
    "toutefois",
    "néanmoins",
    "je souhaiterais",
    "il convient de",
    "dans un premier temps",
    "dans un second temps",
    "par conséquent",
    "en outre",
    "à cet égard",
    "je vous prie de",
}

FRENCH_INFORMAL_MARKERS = {
    "ça, c'est",
    "ça va",
    "ptetre",
    "tjrs",
    "qd",
    "pq",
    "sympa",
    "super",
    "bcp",
    "svp",
    "stp",
    "dsl",
    "mdr",
    "bjr",
    "bsr",
    "chui",
    "jtm",
    "pk",
}

FRENCH_SPELLING_ERRORS = {
    "dificile": ("difficile", 0.05),
    "casserolle": ("casserole", 0.05),
    "legume": ("légume", 0.05),
    "beacoup": ("beaucoup", 0.06),
    "beauocup": ("beaucoup", 0.06),
    "beaucoups": ("beaucoup", 0.06),
    "cuisne": ("cuisine", 0.05),
    "famile": ("famille", 0.06),
    "nouriture": ("nourriture", 0.06),
    "environement": ("environnement", 0.04),
    "experience": ("expérience", 0.03),
    "vrement": ("vraiment", 0.05),
    "preparer": ("préparer", 0.04),
    "premiere": ("première", 0.04),
    "etudier": ("étudier", 0.04),
    "special": ("spécial", 0.04),
    "ideal": ("idéal", 0.04),
    "interessant": ("intéressant", 0.03),
    "interessante": ("intéressante", 0.03),
    "necessaire": ("nécessaire", 0.03),
    "generalement": ("généralement", 0.03),
    "particulierement": ("particulièrement", 0.03),
    "developpement": ("développement", 0.03),
    "ameliorer": ("améliorer", 0.03),
    "amelioration": ("amélioration", 0.03),
    "realiser": ("réaliser", 0.03),
    "reponse": ("réponse", 0.03),
    "probleme": ("problème", 0.03),
    "tres": ("très", 0.03),
    "apres": ("après", 0.03),
    "desole": ("désolé", 0.03),
    "desolee": ("désolée", 0.03),
    "grace a": ("grâce à", 0.03),
    "deja": ("déjà", 0.03),
    "voila": ("voilà", 0.03),
    "francais": ("français", 0.03),
    "etranger": ("étranger", 0.03),
    "etrangere": ("étrangère", 0.03),
    "hopital": ("hôpital", 0.04),
    "hotel": ("hôtel", 0.03),
    "ecole": ("école", 0.03),
    "eleve": ("élève", 0.03),
    "telephone": ("téléphone", 0.03),
    "cinema": ("cinéma", 0.03),
    "medecin": ("médecin", 0.03),
    "prefere": ("préfère", 0.03),
    "fete": ("fête", 0.03),
    "fenetre": ("fenêtre", 0.03),
    "etre": ("être", 0.03),
    "meme": ("même", 0.03),
    "conaitre": ("connaître", 0.05),
    "connaitre": ("connaître", 0.04),
    "maitrise": ("maîtrise", 0.04),
    "naif": ("naïf", 0.03),
    "naive": ("naïve", 0.03),
    "aout": ("août", 0.03),
    "cout": ("coût", 0.03),
    "gouter": ("goûter", 0.03),
    "universite": ("université", 0.03),
    "activite": ("activité", 0.03),
    "societe": ("société", 0.03),
    "securite": ("sécurité", 0.03),
    "realite": ("réalité", 0.03),
    "egalite": ("égalité", 0.03),
    "preference": ("préférence", 0.03),
    "competence": ("compétence", 0.03),
    "cooperation": ("coopération", 0.03),
    "devellopement": ("développement", 0.05),
    "chevals": ("chevaux", 0.05),
    "journals": ("journaux", 0.05),
    "week end": ("week-end", 0.02),
    "aujourdhui": ("aujourd'hui", 0.03),
    "comme meme": ("quand même", 0.05),
    "malgres": ("malgré", 0.03),
    "daccord": ("d'accord", 0.03),
}

FRENCH_USAGE_ERRORS = {
    "je suis d'accorde": "je suis d'accord",
    "c'est moi qui a": "c'est moi qui ai",
    "il faut de": "il faut",
    "demander une question": "poser une question",
    "prendre une décisione": "prendre une décision",
    "faire du progrès": "faire des progrès",
    "sur internet": "sur Internet",
    "écouter à": "écouter",
    "chercher pour": "chercher",
}

FRENCH_GRAMMAR_ERROR_PATTERNS = {
    r"\bque\s+je\s+[aeiouhàâéèêëîïôùûü]\w+": "Use elision after 'que': 'que j...'.",
    r"\bde\s+un\b": "Use 'd'un'.",
    r"\bde\s+une\b": "Use 'd'une'.",
    r"\bje\s+aimes\b": "Use 'j'aime'.",
    r"\btu\s+aime\b": "Use 'tu aimes'.",
    r"\bnous\s+aimes\b": "Use 'nous aimons'.",
    r"\belles?\s+aimez\b": "Check subject-verb agreement.",
    r"\bils\s+sommes\b": "Use 'ils sont'.",
    r"\belles\s+suis\b": "Use 'elles sont'.",
    r"\bje\s+ai\b": "Use 'j'ai'.",
    r"\bje\s+habitee\b": "Check participle/adjective agreement.",
    r"\bje\s+(?:met|fait|dit|prend)\b": "Check the 1st person singular form.",
    r"\bj['e]?\s*ai\s+(?:allé|parti|venu|arrivé|sorti|entré|monté|descendu|resté|tombé)\b": "Movement verbs usually take 'être'.",
    r"\b(?:mes|tes|ses|les|nos|vos|leurs)\s+\w+\s+était\b": "Plural subject should normally take 'étaient'.",
    r"\bun\s+(?:place|journée|heure|idée|erreur)\b": "Check gender agreement.",
    r"\bce\s+est\b": "Use 'c'est'.",
    r"\bje\s+suis\s+fatiguée\b": "Check gender ending only if the speaker is identified as feminine.",
}

COMMON_WORDS = {
    "le", "la", "les", "un", "une", "des", "est", "sont", "être", "et", "ou", "mais", "ne", "pas", "je", "tu",
    "il", "elle", "nous", "vous", "ils", "elles", "quoi", "quel", "qui", "où", "quand", "comment", "de", "du",
    "dans", "sur", "avec", "pour", "par", "à", "au", "aux", "ce", "cette", "ces", "mon", "ma", "mes",
}

LEVEL_ORDER = ["A1-", "A1", "A1+", "A2-", "A2", "A2+", "B1-", "B1", "B1+", "B2-", "B2"]


def _normalize_text(text: str) -> str:
    normalized = (text or "").lower().replace("’", "'")
    return re.sub(r"\s+", " ", normalized).strip()


def _word_pattern(phrase: str) -> str:
    escaped = re.escape(phrase)
    escaped = escaped.replace(r"\ ", r"\s+")
    return rf"(?<!\w){escaped}(?!\w)"


def _count_phrase_hits(text: str, phrases: Iterable[str]) -> int:
    return sum(1 for phrase in phrases if re.search(_word_pattern(phrase), text))


def _collect_phrase_matches(text: str, mapping: Dict[str, str] | Dict[str, Tuple[str, float]], limit: int = 4) -> Tuple[int, List[str], float]:
    count = 0
    penalty = 0.0
    issues: List[str] = []
    for wrong, value in mapping.items():
        if re.search(_word_pattern(wrong), text):
            count += 1
            suggestion = value[0] if isinstance(value, tuple) else value
            penalty += value[1] if isinstance(value, tuple) else 0.0
            if len(issues) < limit:
                issues.append(f"Review '{wrong}' -> '{suggestion}'.")
    return count, issues, penalty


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


def analyze_spelling_fr(text_lower: str, expected_level: str | None = None) -> Tuple[float, List[str], List[str], Dict[str, float]]:
    """Scores French orthography and accents with CEFR-sensitive tolerance."""
    normalized = _normalize_text(text_lower)
    error_count, issues, penalty = _collect_phrase_matches(normalized, FRENCH_SPELLING_ERRORS)
    tolerance = _tolerance(expected_level, low=0.05, high=0.03)
    score = max(0.25, min(1.0, 0.97 - penalty - (error_count * tolerance * 0.35)))
    strengths = ["Orthography and accents are generally controlled."] if error_count == 0 else []
    return score, issues[:4], strengths, {
        "spelling_error_count": float(error_count),
        "spelling_penalty": round(penalty, 4),
        "spelling_tolerance": round(tolerance, 4),
    }


def analyze_punctuation_fr(response_text: str) -> Tuple[float, List[str], List[str], Dict[str, float]]:
    """Scores punctuation and sentence segmentation."""
    text = (response_text or "").strip()
    issues: List[str] = []
    strengths: List[str] = []
    if not text:
        return 0.2, ["Ponctuation inexistante."], [], {"sentence_count": 0.0}

    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    sentence_count = len(sentences)
    punctuation_marks = len(re.findall(r"[,:;.!?]", text))
    word_count = len(text.split())
    score = 0.9

    if not re.search(r"[.!?]$", text):
        score -= 0.15
        issues.append("La réponse devrait se terminer par une ponctuation forte.")
    else:
        strengths.append("Fin de phrase correctement ponctuée.")

    if sentence_count <= 1 and word_count > 18:
        score -= 0.18
        issues.append("Le texte manque de séparation entre les phrases.")
    elif sentence_count >= 2:
        strengths.append("Le texte est segmenté en plusieurs phrases.")

    if punctuation_marks == 0 and word_count > 8:
        score -= 0.18
        issues.append("Ponctuation très limitée.")

    if re.search(r"[!?]{2,}|\.{3,}", text):
        score -= 0.08
        issues.append("Ponctuation expressive excessive.")

    if re.search(r"\s[,.]", text):
        score -= 0.08
        issues.append("Espaces mal placés avant certains signes.")

    return max(0.2, min(1.0, score)), issues, strengths, {
        "sentence_count": float(sentence_count),
        "punctuation_marks": float(punctuation_marks),
    }


def score_morphosyntax_fr(response_text: str, text_lower: str, expected_level: str | None = None) -> float:
    """Scores French morphosyntax with stronger handling of elision and agreement."""
    normalized = _normalize_text(text_lower)
    grammar_count, _ = _collect_regex_matches(normalized, FRENCH_GRAMMAR_ERROR_PATTERNS)
    usage_count, _, _ = _collect_phrase_matches(normalized, FRENCH_USAGE_ERRORS)
    elision_count = sum(
        1
        for pattern in (r"\bje\s+ai\b", r"\bce\s+est\b", r"\bque\s+je\s+[aeiouhàâéèêëîïôùûü]\w+")
        if re.search(pattern, normalized)
    )
    error_weight = (grammar_count * 1.0) + (usage_count * 0.7) + (elision_count * 0.5)
    penalty_unit = _tolerance(expected_level, low=0.07, high=0.105)
    bonus = 0.04 if re.search(r"\b(?:parce que|cependant|donc|bien que|quand)\b", normalized) else 0.0
    return max(0.22, min(0.98, 0.92 - (error_weight * penalty_unit) + bonus))


def score_coherence_fr(response_text: str, word_count: int, text_lower: str, expected_level: str | None = None) -> float:
    """Scores coherence using connectors and progression markers."""
    normalized = _normalize_text(text_lower)
    connector_hits = _count_phrase_hits(normalized, {
        connector
        for connectors in FRENCH_CONNECTORS_BY_LEVEL.values()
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

    progression_markers = _count_phrase_hits(normalized, {"d'abord", "ensuite", "puis", "finalement", "cependant", "donc", "par exemple"})
    progression_score = min(0.25, 0.1 + (progression_markers * 0.05))
    return min(1.0, connector_score + sentence_score + progression_score)


def score_sociolinguistic_fr(text_lower: str, expected_level: str | None = None) -> float:
    """Scores register appropriateness and politeness."""
    normalized = _normalize_text(text_lower)
    words = normalized.split()
    if len(words) < 5:
        return 0.4

    score = 0.65
    politeness_hits = _count_phrase_hits(normalized, FRENCH_POLITENESS_MARKERS)
    formal_hits = _count_phrase_hits(normalized, FRENCH_FORMAL_SIGNALS)
    informal_hits = _count_phrase_hits(normalized, FRENCH_INFORMAL_MARKERS)

    if politeness_hits:
        score += 0.08
    if formal_hits and _level_index(expected_level) >= _level_index("B1"):
        score += min(0.12, formal_hits * 0.04)
    if informal_hits:
        score -= min(0.22, informal_hits * 0.07)

    return max(0.22, min(1.0, score))


def score_lexicon_fr(text_lower: str, word_count: int, expected_level: str | None = None) -> float:
    """Scores lexical range while keeping tolerance appropriate to CEFR level."""
    if word_count < 5:
        return 0.2

    normalized = _normalize_text(text_lower)
    words = re.findall(r"[a-zàâçéèêëîïôûùüÿñæœ'-]+", normalized)
    content_words = [w for w in words if w not in COMMON_WORDS and len(w) > 2]
    if not content_words:
        return 0.25

    diversity = len(set(content_words)) / len(content_words)
    repetition_penalty = 0.08 if len(content_words) >= 8 and diversity < 0.35 else 0.0
    advanced_hits = _count_phrase_hits(
        normalized,
        FRENCH_CONNECTORS_BY_LEVEL["B1"] | FRENCH_CONNECTORS_BY_LEVEL["B1+"] | FRENCH_CONNECTORS_BY_LEVEL["B2"],
    )
    expected_floor = 0.36 if _level_index(expected_level) <= _level_index("A2") else 0.5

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
