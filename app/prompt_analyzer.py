"""Heuristics for prompt intent, required-point extraction, and alignment scoring."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, List, Optional

from .schemas import Language


@dataclass
class PromptAlignmentResult:
    task_type: str
    score: float
    covered_points: List[str]
    missing_points: List[str]
    issues: List[str]
    strengths: List[str]
    suggestions: List[str]
    extracted_points: List[str]
    structure_score: float
    coverage_ratio: float
    topicality_score: float


TASK_RULES = {
    "en": [
        ("process", ["step by step", "how do you", "how you make", "main stages", "instructions", "include the steps"]),
        ("comparison", ["compare", "difference", "similar", "different", "advantages and disadvantages", "both sides", "versus"]),
        ("opinion", ["opinion", "what do you think", "do you agree", "your view", "your point of view", "in your opinion"]),
        ("explanation", ["explain why", "why", "reason", "because", "explain your reasons"]),
        ("narrative", ["tell about", "write about a trip", "remember well", "important day", "journey", "what happened", "memorable"]),
        ("description", ["describe", "what are", "what is", "environment", "place", "scene", "picture"]),
    ],
    "fr": [
        ("process", ["étape par étape", "comment", "préparez", "préparer", "expliquez comment", "les étapes"]),
        ("comparison", ["comparez", "différence", "similaire", "différent", "avantages et inconvénients", "les deux côtés", "contre"]),
        ("opinion", ["votre avis", "que pensez-vous", "êtes-vous d'accord", "opinion", "à votre avis"]),
        ("explanation", ["expliquez pourquoi", "pourquoi", "raison", "parce que", "expliquez vos raisons"]),
        ("narrative", ["racontez", "écrivez sur", "voyage", "journée importante", "souvenir", "ce qui s'est passé", "mémorable"]),
        ("description", ["décrivez", "quel lieu", "que font", "environnement", "lieu", "scène", "image"]),
    ],
}

STRUCTURE_MARKERS = {
    "process": ["first", "then", "next", "after", "finally", "d'abord", "ensuite", "puis", "après", "finalement"],
    "comparison": ["however", "whereas", "while", "on the other hand", "both", "cependant", "alors que", "tandis que", "d'un côté", "d'un autre côté"],
    "opinion": ["i think", "in my opinion", "i believe", "personally", "je pense", "à mon avis", "je crois", "personnellement"],
    "explanation": ["because", "therefore", "so", "for this reason", "parce que", "donc", "car", "c'est pourquoi"],
    "narrative": ["yesterday", "last", "then", "after", "suddenly", "hier", "ensuite", "après", "tout à coup"],
    "description": ["is", "are", "has", "have", "there is", "there are", "est", "sont", "il y a", "avec"],
}

STOPWORDS = {
    "en": {
        "the", "a", "an", "and", "or", "but", "to", "of", "for", "with", "on", "in", "at", "from", "by", "is", "are",
        "was", "were", "be", "this", "that", "these", "those", "your", "you", "they", "them", "their", "what", "who",
        "where", "when", "how", "why", "include", "write", "tell", "give", "make", "sure", "short", "essay", "please",
    },
    "fr": {
        "le", "la", "les", "un", "une", "des", "et", "ou", "mais", "de", "du", "des", "à", "au", "aux", "dans", "sur",
        "avec", "pour", "par", "est", "sont", "ce", "cette", "ces", "qui", "que", "quoi", "où", "quand", "comment",
        "pourquoi", "incluez", "écrivez", "racontez", "donnez", "votre", "vos", "veuillez",
    },
}


def infer_task_type(prompt_text: str, language: Language, rubric_task_type: Optional[str] = None) -> str:
    """Infers task type from the prompt, unless forced by rubric."""
    if rubric_task_type:
        return rubric_task_type

    text = (prompt_text or "").lower()
    rules = TASK_RULES["en" if language == Language.en else "fr"]
    for task_type, markers in rules:
        if any(marker in text for marker in markers):
            return task_type
    return "description"


def _extract_prompt_points(prompt_text: str, language: Language) -> List[str]:
    """Extracts likely required sub-points from bullets and imperative prompts."""
    text = (prompt_text or "").replace("\r", "\n")
    raw_lines = [line.strip(" -•\t") for line in text.split("\n")]
    lines = [line.strip() for line in raw_lines if line.strip()]

    bullet_like = [line for line in lines if len(line.split()) >= 2 and ("?" in line or line[:1].isalpha())]
    if "include:" in text.lower():
        include_part = text.lower().split("include:", 1)[1]
        for chunk in re.split(r"[,\n]", include_part):
            chunk = chunk.strip(" -•\t .")
            if chunk and len(chunk.split()) >= 2:
                bullet_like.append(chunk)
    extracted: List[str] = []
    stopwords = STOPWORDS["en" if language == Language.en else "fr"]

    for line in bullet_like:
        if len(extracted) >= 8:
            break
        cleaned = re.sub(r"[^\w\sÀ-ÿ'-]", " ", line.lower())
        tokens = [tok for tok in cleaned.split() if tok not in stopwords and len(tok) > 2]
        if not tokens:
            continue
        point = " ".join(tokens[:5]).strip()
        if point in {"opinion explain point view", "donnez avis expliquez point vue"}:
            continue
        if point and point not in extracted:
            extracted.append(point)

    return extracted[:6]


def _point_covered(point: str, response_lower: str) -> bool:
    tokens = [tok for tok in re.findall(r"[a-zà-ÿ']+", point.lower()) if len(tok) > 2]
    if not tokens:
        return False
    joined = " ".join(tokens)
    special_groups = [
        ({"people", "person", "who", "family", "personnes"}, {"family", "parents", "children", "child", "mother", "father", "man", "woman", "people", "person", "students", "friends", "couple", "enfants", "famille", "parents", "homme", "femme", "amis"}),
        ({"where", "place", "location", "où", "lieu"}, {"park", "school", "home", "cinema", "library", "room", "street", "city", "country", "parc", "école", "maison", "cinéma", "bibliothèque", "ville", "pays", "restaurant"}),
        ({"doing", "activity", "activities", "what", "font", "doing"}, {"playing", "talking", "eating", "studying", "working", "reading", "walking", "sitting", "cooking", "parlent", "mangent", "étudient", "travaillent", "lisent", "marchent", "assis", "préparent"}),
        ({"feel", "feeling", "feelings", "emotion", "sentent", "sentiment"}, {"happy", "sad", "relaxed", "tired", "excited", "calm", "worried", "heureux", "tristes", "calmes", "fatigués", "contents", "stressés"}),
        ({"opinion", "avis", "view"}, {"i think", "in my opinion", "i believe", "à mon avis", "je pense", "je crois"}),
        ({"reason", "reasons", "why", "raison", "raisons", "pourquoi"}, {"because", "since", "therefore", "parce que", "car", "donc"}),
        ({"advantages", "advantage", "avantages"}, {"advantage", "advantages", "useful", "benefit", "positive", "avantage", "avantages", "utile", "positif"}),
        ({"disadvantages", "disadvantage", "inconvénients", "inconvénient"}, {"disadvantage", "disadvantages", "problem", "negative", "bad", "inconvénient", "inconvénients", "problème", "négatif"}),
        ({"conclusion", "concluding", "conclure"}, {"in conclusion", "to conclude", "finally", "en conclusion", "pour conclure", "finalement"}),
        ({"name", "full name", "nom"}, {"my name is", "i am", "je m'appelle", "mon nom"}),
        ({"from", "country", "city", "ville", "pays"}, {"from", "live in", "i'm from", "je viens", "j'habite", "ville", "pays", "country", "city"}),
        ({"study", "work", "do", "travail", "études"}, {"study", "student", "work", "job", "office", "j'étudie", "je travaille", "étudiant", "travaille"}),
        ({"free time", "hobby", "loisir"}, {"free time", "enjoy", "like", "hobby", "music", "sport", "reading", "temps libre", "j'aime", "loisir", "musique", "sport", "lecture"}),
        ({"learning english", "english", "anglais"}, {"english", "anglais", "learn", "learning", "apprendre", "j'apprends"}),
    ]
    for triggers, evidence in special_groups:
        if any(trigger in joined for trigger in triggers):
            if any(item in response_lower for item in evidence):
                return True

    hits = sum(1 for token in tokens if re.search(rf"(?<!\w){re.escape(token)}(?!\w)", response_lower))
    threshold = 1 if len(tokens) <= 2 else max(2, len(tokens) // 2)
    return hits >= threshold


def _topic_overlap(prompt_text: str, response_text: str, language: Language) -> float:
    stopwords = STOPWORDS["en" if language == Language.en else "fr"]
    prompt_tokens = {
        tok
        for tok in re.findall(r"[a-zà-ÿ']+", (prompt_text or "").lower())
        if tok not in stopwords and len(tok) > 2
    }
    response_tokens = {
        tok
        for tok in re.findall(r"[a-zà-ÿ']+", (response_text or "").lower())
        if tok not in stopwords and len(tok) > 2
    }
    if not response_tokens:
        return 0.0
    if not prompt_tokens:
        return 0.5
    overlap = len(prompt_tokens & response_tokens)
    return min(1.0, overlap / max(2, min(len(prompt_tokens), 8)))


def analyze_prompt_alignment(
    prompt_text: str,
    response_text: str,
    language: Language,
    expected_keywords: List[str],
    required_points: List[str],
    rubric_task_type: Optional[str] = None,
) -> PromptAlignmentResult:
    """Evaluates whether the response addresses the actual task and required content."""
    task_type = infer_task_type(prompt_text, language, rubric_task_type)
    response_lower = (response_text or "").lower()
    issues: List[str] = []
    strengths: List[str] = []
    suggestions: List[str] = []

    topicality_score = _topic_overlap(prompt_text, response_text, language)
    extracted_points = _extract_prompt_points(prompt_text, language)
    coverage_source = [p for p in required_points if p] or [k for k in expected_keywords if k] or extracted_points

    covered_points = [point for point in coverage_source if _point_covered(point, response_lower)]
    missing_points = [point for point in coverage_source if point not in covered_points]

    task_markers = STRUCTURE_MARKERS.get(task_type, [])
    marker_hits = sum(1 for marker in task_markers if marker in response_lower)
    structure_score = min(1.0, marker_hits / 2.0) if task_markers else 0.45
    if coverage_source:
        coverage_ratio = len(covered_points) / len(coverage_source)
    else:
        coverage_ratio = max(0.55, (topicality_score * 0.65) + (structure_score * 0.35))

    if coverage_ratio >= 0.7:
        strengths.append(
            "The response covers most of the requested content."
            if language == Language.en
            else "La réponse couvre l'essentiel de la consigne."
        )
    elif coverage_source:
        issues.append(
            "The response misses important parts of the prompt."
            if language == Language.en
            else "La réponse laisse de côté des éléments importants de la consigne."
        )
        suggestions.append(
            "Address the required points more explicitly."
            if language == Language.en
            else "Traitez plus explicitement les points demandés."
        )

    if structure_score >= 0.5:
        strengths.append(
            f"The response broadly matches the expected {task_type} structure."
            if language == Language.en
            else f"La réponse respecte globalement la structure attendue ({task_type})."
        )
    else:
        issues.append(
            f"The response does not clearly show a {task_type} structure."
            if language == Language.en
            else f"La structure attendue ({task_type}) n'est pas assez visible."
        )
        suggestions.append(
            f"Use clearer markers for a {task_type} task."
            if language == Language.en
            else f"Utilisez des marqueurs plus nets pour une tâche de type {task_type}."
        )

    if topicality_score < 0.2 and len(response_lower.split()) >= 3:
        issues.append(
            "The response appears weakly connected to the prompt topic."
            if language == Language.en
            else "La réponse semble peu liée au sujet de la consigne."
        )
        suggestions.append(
            "Stay closer to the prompt topic."
            if language == Language.en
            else "Restez davantage centré sur le sujet de la consigne."
        )
    elif topicality_score >= 0.4:
        strengths.append(
            "The response stays on topic."
            if language == Language.en
            else "La réponse reste dans le sujet."
        )

    score = min(1.0, (coverage_ratio * 0.5) + (structure_score * 0.25) + (topicality_score * 0.25))

    return PromptAlignmentResult(
        task_type=task_type,
        score=score,
        covered_points=covered_points,
        missing_points=missing_points,
        issues=issues,
        strengths=strengths,
        suggestions=suggestions,
        extracted_points=extracted_points,
        structure_score=structure_score,
        coverage_ratio=coverage_ratio,
        topicality_score=topicality_score,
    )
