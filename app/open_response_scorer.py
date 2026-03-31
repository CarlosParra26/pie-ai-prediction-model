"""
Módulo para evaluar respuestas abiertas usando criterios DELF (CEFR).

Implementa scoring híbrido multiidioma (francés e inglés):
- Basado en reglas + detección de palabras clave
- Análisis del prompt y de la tarea pedida
- Señales detalladas de puntuación, spelling y estructura
- Salida siempre automática, incluso con baja confianza.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, Optional

from .prompt_analyzer import analyze_prompt_alignment
from .schemas import Language, OpenQuestionRubric, RubricBreakdown
from .french_scorer import (
    analyze_punctuation_fr,
    analyze_spelling_fr,
    score_coherence_fr,
    score_lexicon_fr,
    score_morphosyntax_fr,
    score_sociolinguistic_fr,
)
from .english_scorer import (
    analyze_punctuation_en,
    analyze_spelling_en,
    score_coherence_en,
    score_lexicon_en,
    score_morphosyntax_en,
    score_sociolinguistic_en,
)


def detect_language(text: str) -> Language:
    """Detecta el idioma del texto con una heurística ligera."""
    if not text or not text.strip():
        return Language.fr

    text_lower = text.lower()
    french_markers = {
        "je", "tu", "il", "elle", "nous", "vous", "ils", "elles",
        "le", "la", "les", "un", "une", "des",
        "pas", "ne", "aujourd'hui", "demain", "hier",
    }
    english_markers = {
        "the", "is", "are", "was", "were", "be",
        "a", "an", "this", "that", "these", "those",
        "and", "or", "but", "if", "because", "will",
    }

    words = set(re.findall(r"[a-zà-ÿ']+", text_lower))
    french_score = len(words & french_markers)
    english_score = len(words & english_markers)
    if english_score > french_score + 1:
        return Language.en
    return Language.fr


@dataclass
class OpenResponseScore:
    """Resultado de evaluación de respuesta abierta."""

    score: float
    rubric_breakdown: RubricBreakdown
    confidence: float
    needs_human_review: bool
    explanation: str
    language_detected: Language
    detected_issues: list[str]
    strengths: list[str]
    revision_suggestions: list[str]
    evaluation_details: Dict[str, object]


class OpenResponseScorer:
    """Evaluador de respuestas abiertas con criterios DELF/CEFR multiidioma."""

    def __init__(self, confidence_threshold: float = 0.6):
        self.confidence_threshold = confidence_threshold

    def score(
        self,
        response_text: str,
        rubric: OpenQuestionRubric,
        prompt_text: str = "",
        language: Optional[Language] = None,
        expected_keywords: Optional[list[str]] = None,
        min_word_count: Optional[int] = None,
        provided_word_count: Optional[int] = None,
        time_spent_sec: float = 0.0,
        scoring_mode: str = "writing",
    ) -> OpenResponseScore:
        """Evalúa una respuesta abierta contra una rúbrica DELF."""
        if language is None:
            language = detect_language(response_text)

        if not response_text or not response_text.strip():
            empty_breakdown = RubricBreakdown(
                task_realisation=0.0,
                coherence=0.0,
                sociolinguistic=0.0,
                lexicon=0.0,
                morphosyntax=0.0,
            )
            return OpenResponseScore(
                score=0.0,
                rubric_breakdown=empty_breakdown,
                confidence=1.0,
                needs_human_review=False,
                explanation="Empty response." if language == Language.en else "Respuesta vacía.",
                language_detected=language,
                detected_issues=[],
                strengths=[],
                revision_suggestions=[],
                evaluation_details={},
            )

        expected_keywords = expected_keywords or rubric.expected_keywords
        text_lower = response_text.lower().strip()
        word_count = provided_word_count if isinstance(provided_word_count, int) and provided_word_count >= 0 else len(text_lower.split())
        effective_min_word_count = int(min_word_count) if isinstance(min_word_count, int) and min_word_count > 0 else rubric.expected_min_words

        detailed_analysis = self._compute_detailed_analysis(
            prompt_text=prompt_text,
            response_text=response_text,
            rubric=rubric,
            language=language,
            expected_keywords=expected_keywords,
            word_count=word_count,
            effective_min_word_count=effective_min_word_count,
            time_spent_sec=time_spent_sec,
            scoring_mode=scoring_mode,
        )

        breakdown = self._compute_rubric_breakdown(
            prompt_text=prompt_text,
            response_text=response_text,
            word_count=word_count,
            rubric=rubric,
            language=language,
            expected_keywords=expected_keywords,
            detailed_analysis=detailed_analysis,
            effective_min_word_count=effective_min_word_count,
            scoring_mode=scoring_mode,
        )

        score = breakdown.weighted_score(rubric.criteria_weights)
        score = self._apply_score_caps(
            score=float(score),
            word_count=word_count,
            detailed_analysis=detailed_analysis,
            effective_min_word_count=effective_min_word_count,
        )
        confidence = self._compute_confidence(
            word_count=word_count,
            rubric=rubric,
            breakdown=breakdown,
            detailed_analysis=detailed_analysis,
            effective_min_word_count=effective_min_word_count,
            time_spent_sec=time_spent_sec,
            scoring_mode=scoring_mode,
        )
        explanation = self._build_explanation(
            word_count=word_count,
            rubric=rubric,
            breakdown=breakdown,
            confidence=confidence,
            language=language,
            detailed_analysis=detailed_analysis,
            effective_min_word_count=effective_min_word_count,
            scoring_mode=scoring_mode,
        )

        return OpenResponseScore(
            score=float(score),
            rubric_breakdown=breakdown,
            confidence=float(confidence),
            needs_human_review=False,
            explanation=explanation,
            language_detected=language,
            detected_issues=detailed_analysis["issues"],
            strengths=detailed_analysis["strengths"],
            revision_suggestions=detailed_analysis["suggestions"],
            evaluation_details=detailed_analysis["details"],
        )

    def _compute_rubric_breakdown(
        self,
        prompt_text: str,
        response_text: str,
        word_count: int,
        rubric: OpenQuestionRubric,
        language: Language,
        expected_keywords: list[str],
        detailed_analysis: Dict[str, object],
        effective_min_word_count: int,
        scoring_mode: str,
    ) -> RubricBreakdown:
        """Calcula el breakdown por criterio DELF."""
        text_lower = response_text.lower()
        task_score = self._score_task_realisation(
            prompt_text=prompt_text,
            response_text=response_text,
            word_count=word_count,
            text_lower=text_lower,
            rubric=rubric,
            expected_keywords=expected_keywords,
            language=language,
            detailed_analysis=detailed_analysis,
            effective_min_word_count=effective_min_word_count,
            scoring_mode=scoring_mode,
        )
        coherence_score = self._score_coherence(
            response_text=response_text,
            word_count=word_count,
            text_lower=text_lower,
            rubric=rubric,
            language=language,
            detailed_analysis=detailed_analysis,
            scoring_mode=scoring_mode,
        )
        socio_score = self._score_sociolinguistic(
            text_lower=text_lower,
            rubric=rubric,
            language=language,
            scoring_mode=scoring_mode,
        )
        lexicon_score = self._score_lexicon(
            text_lower=text_lower,
            word_count=word_count,
            rubric=rubric,
            language=language,
            detailed_analysis=detailed_analysis,
            scoring_mode=scoring_mode,
        )
        morphosyntax_score = self._score_morphosyntax(
            response_text=response_text,
            text_lower=text_lower,
            rubric=rubric,
            language=language,
            detailed_analysis=detailed_analysis,
            scoring_mode=scoring_mode,
        )
        return RubricBreakdown(
            task_realisation=float(task_score),
            coherence=float(coherence_score),
            sociolinguistic=float(socio_score),
            lexicon=float(lexicon_score),
            morphosyntax=float(morphosyntax_score),
        )

    def _score_task_realisation(
        self,
        prompt_text: str,
        response_text: str,
        word_count: int,
        text_lower: str,
        rubric: OpenQuestionRubric,
        expected_keywords: list[str],
        language: Language,
        detailed_analysis: Dict[str, object],
        effective_min_word_count: int,
        scoring_mode: str,
    ) -> float:
        """Evalúa si se realizó la tarea con cobertura suficiente del prompt."""
        min_words = effective_min_word_count
        target_words = max(min_words * 2, 50)
        shortfall_ratio = max(0.0, (min_words - word_count) / min_words) if min_words else 0.0
        if word_count < min_words:
            length_score = max(0.1, word_count / min_words * 0.4)
            if shortfall_ratio <= 0.1:
                length_score = max(length_score, 0.52)
            elif shortfall_ratio <= 0.2:
                length_score = max(length_score, 0.45)
        elif word_count <= target_words:
            length_score = 0.4 + (word_count - min_words) / (target_words - min_words) * 0.35
        else:
            length_score = min(0.8, 0.75 + (word_count - target_words) / 100 * 0.05)

        keywords_score = 0.2
        if expected_keywords:
            found = sum(1 for kw in expected_keywords if kw.lower() in text_lower)
            keywords_score = 0.2 + (found / len(expected_keywords) * 0.2)

        prompt_alignment = detailed_analysis["details"].get("prompt_alignment_score", 0.5)
        development_signal = float(detailed_analysis["details"].get("development_signal", 0.75))
        mode_adjustment = 0.04 if scoring_mode == "speaking_transcript" else 0.0
        return min(
            1.0,
            (length_score * 0.38)
            + (keywords_score * 0.24)
            + (float(prompt_alignment) * 0.30)
            + (development_signal * 0.08),
        ) + mode_adjustment

    def _score_coherence(
        self,
        response_text: str,
        word_count: int,
        text_lower: str,
        rubric: OpenQuestionRubric,
        language: Language,
        detailed_analysis: Dict[str, object],
        scoring_mode: str,
    ) -> float:
        """Evalúa coherencia y cohesión integrando puntuación."""
        if language == Language.en:
            base = score_coherence_en(response_text, word_count, text_lower, rubric.level.value)
        else:
            base = score_coherence_fr(response_text, word_count, text_lower, rubric.level.value)
        punctuation_score = float(detailed_analysis["details"].get("punctuation_score", 0.7))
        content_adequacy = float(detailed_analysis["details"].get("content_adequacy_score", 0.7))
        punctuation_weight = 0.08 if scoring_mode == "speaking_transcript" else 0.2
        blended = min(1.0, (base * (1.0 - punctuation_weight)) + (punctuation_score * punctuation_weight))
        if content_adequacy < 0.35:
            blended = min(blended, 0.32)
        elif content_adequacy < 0.5:
            blended = min(blended, 0.45)
        return blended

    def _score_sociolinguistic(
        self,
        text_lower: str,
        rubric: OpenQuestionRubric,
        language: Language,
        scoring_mode: str,
    ) -> float:
        if language == Language.en:
            score = score_sociolinguistic_en(text_lower, rubric.level.value)
        else:
            score = score_sociolinguistic_fr(text_lower, rubric.level.value)
        if scoring_mode == "speaking_transcript":
            score = min(1.0, score + 0.04)
        return score

    def _score_lexicon(
        self,
        text_lower: str,
        word_count: int,
        rubric: OpenQuestionRubric,
        language: Language,
        detailed_analysis: Dict[str, object],
        scoring_mode: str,
    ) -> float:
        """Evalúa variedad léxica integrando precisión ortográfica."""
        if language == Language.en:
            base = score_lexicon_en(text_lower, word_count, rubric.level.value)
        else:
            base = score_lexicon_fr(text_lower, word_count, rubric.level.value)
        spelling_score = float(detailed_analysis["details"].get("spelling_score", 0.7))
        content_adequacy = float(detailed_analysis["details"].get("content_adequacy_score", 0.7))
        spelling_weight = 0.1 if scoring_mode == "speaking_transcript" else 0.25
        blended = min(1.0, (base * (1.0 - spelling_weight)) + (spelling_score * spelling_weight))
        if content_adequacy < 0.35:
            blended = min(blended, 0.3)
        elif content_adequacy < 0.5:
            blended = min(blended, 0.42)
        return blended

    def _score_morphosyntax(
        self,
        response_text: str,
        text_lower: str,
        rubric: OpenQuestionRubric,
        language: Language,
        detailed_analysis: Dict[str, object],
        scoring_mode: str,
    ) -> float:
        """Evalúa morfosintaxis y penaliza problemas severos de puntuación."""
        if language == Language.en:
            base = score_morphosyntax_en(response_text, text_lower, rubric.level.value)
        else:
            base = score_morphosyntax_fr(response_text, text_lower, rubric.level.value)
        punctuation_score = float(detailed_analysis["details"].get("punctuation_score", 0.7))
        content_adequacy = float(detailed_analysis["details"].get("content_adequacy_score", 0.7))
        punctuation_weight = 0.05 if scoring_mode == "speaking_transcript" else 0.15
        blended = min(1.0, (base * (1.0 - punctuation_weight)) + (punctuation_score * punctuation_weight))
        if scoring_mode == "speaking_transcript":
            blended = min(1.0, blended + 0.05)
        if content_adequacy < 0.35:
            blended = min(blended, 0.38)
        elif content_adequacy < 0.5:
            blended = min(blended, 0.52)
        return blended

    def _compute_detailed_analysis(
        self,
        prompt_text: str,
        response_text: str,
        rubric: OpenQuestionRubric,
        language: Language,
        expected_keywords: list[str],
        word_count: int,
        effective_min_word_count: int,
        time_spent_sec: float,
        scoring_mode: str,
    ) -> Dict[str, object]:
        """Construye señales detalladas para feedback al front."""
        text_lower = response_text.lower().strip()
        prompt_alignment = analyze_prompt_alignment(
            prompt_text=prompt_text,
            response_text=response_text,
            language=language,
            expected_keywords=expected_keywords,
            required_points=rubric.required_points,
            rubric_task_type=rubric.task_type,
        )

        if language == Language.en:
            punctuation_score, punctuation_issues, punctuation_strengths, punctuation_metrics = analyze_punctuation_en(response_text)
            spelling_score, spelling_issues, spelling_strengths, spelling_metrics = analyze_spelling_en(
                text_lower,
                rubric.level.value,
            )
        else:
            punctuation_score, punctuation_issues, punctuation_strengths, punctuation_metrics = analyze_punctuation_fr(response_text)
            spelling_score, spelling_issues, spelling_strengths, spelling_metrics = analyze_spelling_fr(
                text_lower,
                rubric.level.value,
            )

        development_signal, development_issues, development_strengths, development_details = self._analyze_completion_signals(
            word_count=word_count,
            effective_min_word_count=effective_min_word_count,
            time_spent_sec=time_spent_sec,
            language=language,
        )
        authenticity_signal, authenticity_issues, authenticity_strengths, authenticity_details = self._analyze_authenticity_signals(
            response_text=response_text,
            language=language,
        )
        content_adequacy_score = self._compute_content_adequacy(
            prompt_alignment_score=prompt_alignment.score,
            coverage_ratio=prompt_alignment.coverage_ratio,
            topicality_score=prompt_alignment.topicality_score,
            structure_score=prompt_alignment.structure_score,
            development_signal=development_signal,
            authenticity_signal=authenticity_signal,
            word_count=word_count,
        )

        issues = self._dedupe_items(
            prompt_alignment.issues
            + punctuation_issues
            + spelling_issues
            + development_issues
            + authenticity_issues
        )
        strengths = self._dedupe_items(
            prompt_alignment.strengths
            + punctuation_strengths
            + spelling_strengths
            + development_strengths
            + authenticity_strengths
        )
        suggestions = self._dedupe_items(
            prompt_alignment.suggestions
            + self._build_language_suggestions(
                language=language,
                punctuation_score=punctuation_score,
                spelling_score=spelling_score,
                missing_points=prompt_alignment.missing_points,
                development_signal=development_signal,
            )
        )

        details: Dict[str, object] = {
            "automation_status": "fully_automatic",
            "scoring_mode": scoring_mode,
            "expected_level": rubric.level.value,
            "min_word_count": effective_min_word_count,
            "word_count": word_count,
            "time_spent_sec": round(float(time_spent_sec), 4),
            "prompt_task_type": prompt_alignment.task_type,
            "prompt_alignment_score": round(prompt_alignment.score, 4),
            "covered_points": prompt_alignment.covered_points,
            "missing_points": prompt_alignment.missing_points,
            "development_signal": round(development_signal, 4),
            "authenticity_signal": round(authenticity_signal, 4),
            "content_adequacy_score": round(content_adequacy_score, 4),
            "punctuation_score": round(punctuation_score, 4),
            "spelling_score": round(spelling_score, 4),
            "punctuation_metrics": punctuation_metrics,
            "spelling_metrics": spelling_metrics,
            "completion_metrics": development_details,
            "authenticity_metrics": authenticity_details,
        }
        return {
            "issues": issues,
            "strengths": strengths,
            "suggestions": suggestions,
            "details": details,
        }

    def _compute_confidence(
        self,
        word_count: int,
        rubric: OpenQuestionRubric,
        breakdown: RubricBreakdown,
        detailed_analysis: Dict[str, object],
        effective_min_word_count: int,
        time_spent_sec: float,
        scoring_mode: str,
    ) -> float:
        """Calcula la confianza penalizando por respuestas débiles o poco consistentes."""
        min_words = effective_min_word_count
        if word_count < min_words:
            length_factor = 0.3 + (word_count / min_words) * 0.3
        elif word_count < min_words * 2:
            length_factor = 0.7
        else:
            length_factor = 0.85

        scores = [
            breakdown.task_realisation,
            breakdown.coherence,
            breakdown.sociolinguistic,
            breakdown.lexicon,
            breakdown.morphosyntax,
        ]
        avg_score = sum(scores) / len(scores)
        variance = sum((s - avg_score) ** 2 for s in scores) / len(scores)
        std_dev = variance ** 0.5
        consistency_factor = max(0.2, 1.0 - std_dev)

        error_penalty = 0.0
        if breakdown.morphosyntax < 0.65:
            error_penalty += 0.15
        if breakdown.lexicon < 0.55:
            error_penalty += 0.10
        if breakdown.sociolinguistic < 0.55:
            error_penalty += 0.08

        punctuation_score = float(detailed_analysis["details"].get("punctuation_score", 0.7))
        spelling_score = float(detailed_analysis["details"].get("spelling_score", 0.7))
        if punctuation_score < 0.6 and scoring_mode != "speaking_transcript":
            error_penalty += 0.06
        if spelling_score < 0.6 and scoring_mode != "speaking_transcript":
            error_penalty += 0.06

        development_signal = float(detailed_analysis["details"].get("development_signal", 0.75))
        if development_signal < 0.45:
            error_penalty += 0.08
        elif development_signal < 0.6:
            error_penalty += 0.04

        long_answer_bonus = 0.05 if word_count >= min_words * 1.5 else 0.0
        time_bonus = 0.03 if time_spent_sec >= 45 and word_count >= max(8, min_words * 0.6) else 0.0
        asr_tolerance_bonus = 0.06 if scoring_mode == "speaking_transcript" else 0.0
        confidence = (length_factor * 0.6 + consistency_factor * 0.4) - error_penalty + long_answer_bonus + time_bonus + asr_tolerance_bonus
        return min(1.0, max(0.1, confidence))

    def _build_explanation(
        self,
        word_count: int,
        rubric: OpenQuestionRubric,
        breakdown: RubricBreakdown,
        confidence: float,
        language: Language,
        detailed_analysis: Dict[str, object],
        effective_min_word_count: int,
        scoring_mode: str,
    ) -> str:
        """Construye una explicación legible de la evaluación."""
        parts = []
        is_english = language == Language.en

        if word_count < effective_min_word_count:
            if is_english:
                parts.append(f"Insufficient length ({word_count} words, guidance minimum {effective_min_word_count}).")
            else:
                parts.append(f"Longitud insuficiente ({word_count} palabras, mínimo orientativo {effective_min_word_count}).")
        else:
            if is_english:
                parts.append(f"Adequate length ({word_count} words).")
            else:
                parts.append(f"Longitud adecuada ({word_count} palabras).")

        criteria_names = {
            "task_realisation": "Task Realisation" if is_english else "Réalisation de la tâche",
            "coherence": "Coherence and Cohesion" if is_english else "Cohérence/Cohésion",
            "sociolinguistic": "Sociolinguistic Adequacy" if is_english else "Adéquation sociolinguistique",
            "lexicon": "Lexical Range" if is_english else "Lexique",
            "morphosyntax": "Morphosyntax" if is_english else "Morphosyntaxe",
        }
        weakest = min(
            [
                ("task_realisation", breakdown.task_realisation),
                ("coherence", breakdown.coherence),
                ("sociolinguistic", breakdown.sociolinguistic),
                ("lexicon", breakdown.lexicon),
                ("morphosyntax", breakdown.morphosyntax),
            ],
            key=lambda x: x[1],
        )
        if weakest[1] < 0.5:
            if is_english:
                parts.append(f"Weakness: {criteria_names[weakest[0]]} (score: {weakest[1]:.2f}).")
            else:
                parts.append(f"Punto débil: {criteria_names[weakest[0]]} (score: {weakest[1]:.2f}).")

        if confidence < 0.6:
            if is_english:
                parts.append(f"Low confidence ({confidence:.2f}). Automatic score with limited certainty.")
            else:
                parts.append(f"Confianza baja ({confidence:.2f}). Puntuación automática con certeza limitada.")

        details = detailed_analysis["details"]
        task_type = details.get("prompt_task_type")
        missing_points = details.get("missing_points", [])
        development_signal = float(details.get("development_signal", 0.0))
        punctuation_score = float(details.get("punctuation_score", 0.0))
        spelling_score = float(details.get("spelling_score", 0.0))

        if task_type:
            parts.append(
                f"Prompt type detected: {task_type}."
                if is_english
                else f"Type de consigne détecté: {task_type}."
            )
        if missing_points:
            parts.append(
                "Some requested points are missing."
                if is_english
                else "Certains points demandés sont absents."
            )
        if development_signal < 0.45:
            parts.append(
                "The response looks underdeveloped for the task."
                if is_english
                else "La réponse semble peu développée pour la tâche."
            )
        if punctuation_score < 0.65:
            parts.append(
                "Punctuation weakens readability."
                if is_english
                else "La ponctuation réduit la lisibilité."
            )
        if spelling_score < 0.65:
            parts.append(
                "Spelling accuracy needs improvement."
                if is_english
                else "L'orthographe doit être améliorée."
            )
        if scoring_mode == "speaking_transcript":
            parts.append(
                "Speech transcript mode: minor ASR or audio artifacts are treated more leniently."
                if is_english
                else "Mode transcription orale : les petits artefacts ASR ou audio sont traités avec plus de tolérance."
            )

        return " ".join(parts) if parts else ("No comments." if is_english else "Sin comentarios.")

    def _build_language_suggestions(
        self,
        language: Language,
        punctuation_score: float,
        spelling_score: float,
        missing_points: list[str],
        development_signal: float,
    ) -> list[str]:
        suggestions: list[str] = []
        if punctuation_score < 0.7:
            suggestions.append(
                "Use clearer sentence boundaries and final punctuation."
                if language == Language.en
                else "Utilisez des phrases mieux délimitées et une ponctuation finale claire."
            )
        if spelling_score < 0.7:
            suggestions.append(
                "Review spelling before submitting."
                if language == Language.en
                else "Relisez l'orthographe avant de valider la réponse."
            )
        if missing_points:
            suggestions.append(
                "Cover every requested idea from the prompt."
                if language == Language.en
                else "Couvrez toutes les idées demandées dans la consigne."
            )
        if development_signal < 0.6:
            suggestions.append(
                "Develop the answer a bit more with details and examples."
                if language == Language.en
                else "Développez davantage la réponse avec des détails et des exemples."
            )
        return suggestions

    def _analyze_authenticity_signals(
        self,
        response_text: str,
        language: Language,
    ) -> tuple[float, list[str], list[str], Dict[str, object]]:
        """Detects placeholder or non-substantive answers that should be capped aggressively."""
        normalized = (response_text or "").strip().lower()
        issues: list[str] = []
        strengths: list[str] = []

        placeholder_markers = [
            "mock transcription",
            "spoken response",
            "placeholder",
            "lorem ipsum",
            "test response",
            "dummy response",
        ]
        vague_short_markers = [
            "i don't know",
            "idk",
            "not really",
            "maybe",
            "i guess",
        ]

        placeholder_hit = any(marker in normalized for marker in placeholder_markers)
        vague_short_hit = any(marker in normalized for marker in vague_short_markers)

        signal = 1.0
        if placeholder_hit:
            signal = 0.15
            issues.append(
                "The response looks like a placeholder rather than a real answer."
                if language == Language.en
                else "La réponse ressemble à un texte factice plutôt qu'à une vraie réponse."
            )
        elif vague_short_hit and len(normalized.split()) <= 6:
            signal = 0.45
            issues.append(
                "The response is too vague to demonstrate the requested task."
                if language == Language.en
                else "La réponse est trop vague pour démontrer la tâche demandée."
            )
        else:
            strengths.append(
                "The response appears to be an authentic attempt."
                if language == Language.en
                else "La réponse semble être une tentative authentique."
            )

        return signal, issues, strengths, {
            "placeholder_detected": placeholder_hit,
            "vague_short_answer_detected": vague_short_hit and len(normalized.split()) <= 6,
        }

    def _apply_score_caps(
        self,
        score: float,
        word_count: int,
        detailed_analysis: Dict[str, object],
        effective_min_word_count: int,
    ) -> float:
        """Caps inflated scores for extremely short, incomplete, or placeholder responses."""
        details = detailed_analysis["details"]
        development_signal = float(details.get("development_signal", 0.75))
        prompt_alignment = float(details.get("prompt_alignment_score", 0.5))
        authenticity_signal = float(details.get("authenticity_signal", 1.0))
        content_adequacy = float(details.get("content_adequacy_score", 0.7))
        shortfall_ratio = float((details.get("completion_metrics") or {}).get("shortfall_ratio", 0.0))

        cap = 1.0
        if authenticity_signal <= 0.2:
            cap = min(cap, 0.18)
        elif content_adequacy <= 0.18:
            cap = min(cap, 0.16)
        elif word_count <= 5 and shortfall_ratio >= 0.8:
            cap = min(cap, 0.22)
        elif word_count <= 8 and shortfall_ratio >= 0.65 and prompt_alignment < 0.45:
            cap = min(cap, 0.3)
        elif development_signal < 0.4 and prompt_alignment < 0.4:
            cap = min(cap, 0.35)
        elif effective_min_word_count > 0 and word_count < max(6, int(effective_min_word_count * 0.25)):
            cap = min(cap, 0.42)

        return min(score, cap)

    def _compute_content_adequacy(
        self,
        prompt_alignment_score: float,
        coverage_ratio: float,
        topicality_score: float,
        structure_score: float,
        development_signal: float,
        authenticity_signal: float,
        word_count: int,
    ) -> float:
        """Measures whether the response contains enough relevant content to deserve language-credit."""
        adequacy = (
            (prompt_alignment_score * 0.22)
            + (coverage_ratio * 0.20)
            + (topicality_score * 0.24)
            + (structure_score * 0.12)
            + (development_signal * 0.12)
            + (authenticity_signal * 0.10)
        )
        if word_count <= 4:
            adequacy *= 0.65
        elif word_count <= 8:
            adequacy *= 0.82
        return max(0.0, min(1.0, adequacy))

    def _analyze_completion_signals(
        self,
        word_count: int,
        effective_min_word_count: int,
        time_spent_sec: float,
        language: Language,
    ) -> tuple[float, list[str], list[str], Dict[str, object]]:
        """Uses word-count and time as supportive evidence of completeness, never as a hard gate."""
        if effective_min_word_count <= 0:
            return 0.8, [], [], {}

        shortfall_words = max(0, effective_min_word_count - word_count)
        shortfall_ratio = shortfall_words / effective_min_word_count if effective_min_word_count else 0.0
        low_time = time_spent_sec > 0 and time_spent_sec < max(20.0, effective_min_word_count * 1.2)

        if shortfall_ratio <= 0.08:
            signal = 0.92
        elif shortfall_ratio <= 0.2:
            signal = 0.82
        elif shortfall_ratio <= 0.4:
            signal = 0.68
        else:
            signal = 0.46

        if low_time and shortfall_ratio > 0.25:
            signal -= 0.12
        elif low_time and shortfall_ratio > 0.1:
            signal -= 0.05

        signal = max(0.25, min(1.0, signal))
        issues: list[str] = []
        strengths: list[str] = []

        if shortfall_ratio > 0.35 and low_time:
            issues.append(
                "The response may be incomplete given its length and writing time."
                if language == Language.en
                else "La réponse peut être incomplète au vu de sa longueur et du temps de rédaction."
            )
        elif shortfall_ratio > 0.2:
            issues.append(
                "The response is shorter than the recommended development for this task."
                if language == Language.en
                else "La réponse est plus courte que le développement recommandé pour cette tâche."
            )
        elif word_count >= effective_min_word_count * 0.9:
            strengths.append(
                "The response is close to the target length for the task."
                if language == Language.en
                else "La réponse est proche de la longueur attendue pour la tâche."
            )

        return signal, issues, strengths, {
            "shortfall_words": shortfall_words,
            "shortfall_ratio": round(shortfall_ratio, 4),
            "low_time_signal": low_time,
        }

    def _dedupe_items(self, items: list[str]) -> list[str]:
        seen = set()
        out: list[str] = []
        for item in items:
            if not item or item in seen:
                continue
            seen.add(item)
            out.append(item)
        return out[:6]

    def reconcile_scores(
        self,
        auto_score: float,
        human_score: float,
        human_weight: float = 0.8,
    ) -> float:
        """Reconcilia score automático con score humano."""
        return human_weight * human_score + (1 - human_weight) * auto_score
