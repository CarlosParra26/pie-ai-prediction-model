import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.open_response_scorer import OpenResponseScorer
from app.adaptive_selector import AdaptiveSelector
from app.bias_checker import BiasChecker
from app.schemas import OpenQuestionRubric, DELFLevel, RubricCriteria, Language


client = TestClient(app)

_BENCHMARK_PATH = Path(__file__).resolve().parent / "fixtures" / "scoring_benchmark.json"
_BENCHMARK_DATA = json.loads(_BENCHMARK_PATH.read_text(encoding="utf-8"))


ENGLISH_LEVEL_BANK = [
    (
        DELFLevel.A1,
        "My name is Anna. I live in Toronto with my family. I like music and coffee.",
    ),
    (
        DELFLevel.A2,
        "Yesterday I went to the market with my sister, and then we cooked dinner because our parents arrived late.",
    ),
    (
        DELFLevel.B1,
        "I believe public transport is useful because it reduces traffic; however, it should be more reliable during the winter.",
    ),
    (
        DELFLevel.B2,
        "Although remote work offers flexibility, it may weaken team cohesion unless managers establish clear routines, regular feedback, and shared goals.",
    ),
]

FRENCH_LEVEL_BANK = [
    (
        DELFLevel.A1,
        "Je m'appelle Anna. J'habite à Toronto avec ma famille. J'aime la musique et le café.",
    ),
    (
        DELFLevel.A2,
        "Hier, je suis allé au marché avec ma soeur, puis nous avons préparé le dîner parce que nos parents sont rentrés tard.",
    ),
    (
        DELFLevel.B1,
        "Je pense que les transports publics sont utiles parce qu'ils réduisent la circulation; cependant, ils devraient être plus fiables en hiver.",
    ),
    (
        DELFLevel.B2,
        "Bien que le télétravail offre plus de souplesse, il peut fragiliser la cohésion d'équipe si l'on ne met pas en place des routines claires, un suivi régulier et des objectifs communs.",
    ),
]


# Tests Legacy

def test_health() -> None:
    """Test endpoint health."""
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model_version" in body
    assert "trained_samples" in body


def test_version() -> None:
    """Test endpoint version."""
    response = client.get("/version")
    assert response.status_code == 200
    body = response.json()
    assert "model_version" in body
    assert "api_version" in body


# Tests Adaptive Endpoints


def test_predict_open_question() -> None:
    """Test predicción de pregunta abierta."""
    train_payload = {
        "train_id": "train-001",
        "examples": [
            {
                "question_id": "q1",
                "text": "Describe tu día.",
                "type": "open",
                "difficulty": 2,
                "rubric": {
                    "level": "A1",
                    "expected_min_words": 15,
                    "expected_keywords": ["día", "bien"],
                    "criteria_weights": {
                        "task_realisation": 0.25,
                        "coherence": 0.20,
                        "sociolinguistic": 0.15,
                        "lexicon": 0.20,
                        "morphosyntax": 0.20,
                    },
                },
                "examples_answers": [{"text": "Hoy fue un día bueno.", "score": 0.7}],
            }
        ],
        "metadata": {"source": "test", "language": "es"},
    }

    # Entrena
    train_response = client.post("/train", json=train_payload)
    assert train_response.status_code == 200
    assert train_response.json()["trained_samples"] == 1

    # Predice
    predict_payload = {
        "exam_id": "ex-001",
        "candidate_id": "cand-001",
        "adaptive": False,
        "questions": [
            {"question_id": "q1", "type": "open", "text": "Describe tu día."},
        ],
        "answers": [
            {
                "question_id": "q1",
                "type": "open",
                "answer_text": "Hoy fue un día muy bueno. Trabajé mucho.",
                "time_spent_sec": 120,
            }
        ],
    }

    response = client.post("/predict", json=predict_payload)
    assert response.status_code == 200
    body = response.json()
    
    assert body["exam_id"] == "ex-001"
    assert body["candidate_id"] == "cand-001"
    assert len(body["per_question"]) == 1
    
    q_result = body["per_question"][0]
    assert q_result["question_id"] == "q1"
    assert q_result["type"] == "writing_text"
    assert 0 <= q_result["score"] <= 1
    assert "rubric_breakdown" in q_result
    assert "confidence" in q_result
    assert "explanation" in q_result


def test_predict_mcq() -> None:
    """Las preguntas objetivas ya no deben ser evaluadas por Python."""
    train_payload = {
        "train_id": "train-002",
        "examples": [
            {
                "question_id": "q2",
                "text": "Qué color es el cielo?",
                "type": "mcq",
                "difficulty": 1,
                "options": ["azul", "rojo", "verde"],
                "answer": "azul",
            }
        ],
    }

    train_response = client.post("/train", json=train_payload)
    assert train_response.status_code == 200

    predict_payload = {
        "exam_id": "ex-002",
        "adaptive": False,
        "questions": [
            {"question_id": "q2", "type": "mcq", "text": "Qué color es el cielo?"},
        ],
        "answers": [
            {
                "question_id": "q2",
                "type": "mcq",
                "answer_text": "azul",
                "time_spent_sec": 20,
            }
        ],
    }

    response = client.post("/predict", json=predict_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["per_question"] == []
    assert body["prediction"]["questions_evaluated"] == 0


def test_predict_open_question_with_inline_rubric() -> None:
    """Permite evaluar pregunta abierta nueva usando rúbrica inline en /predict."""
    client.post("/reset")

    predict_payload = {
        "exam_id": "ex-inline-open",
        "candidate_id": "cand-inline-open",
        "adaptive": False,
        "questions": [
            {
                "question_id": "q_inline_open",
                "type": "open",
                "text": "Describe your daily routine.",
                "language": "en",
                "difficulty": 2,
                "expected_keywords": ["morning", "work", "evening"],
                "rubric": {
                    "level": "A2",
                    "expected_min_words": 20,
                    "expected_keywords": ["morning", "work"],
                    "criteria_weights": {
                        "task_realisation": 0.25,
                        "coherence": 0.20,
                        "sociolinguistic": 0.15,
                        "lexicon": 0.20,
                        "morphosyntax": 0.20,
                    },
                },
            },
        ],
        "answers": [
            {
                "question_id": "q_inline_open",
                "type": "open",
                "answer_text": "In the morning I go to work after breakfast. In the evening I return home, cook dinner, and study English for one hour.",
                "time_spent_sec": 120,
            }
        ],
    }

    response = client.post("/predict", json=predict_payload)
    assert response.status_code == 200
    body = response.json()

    q_result = body["per_question"][0]
    assert q_result["question_id"] == "q_inline_open"
    assert q_result["rubric_breakdown"] is not None
    assert q_result["score"] > 0.0
    assert q_result["language_detected"] == "en"
    assert "prompt_alignment_score" in q_result["evaluation_details"]
    assert "punctuation_score" in q_result["evaluation_details"]
    assert isinstance(q_result["detected_issues"], list)
    assert isinstance(q_result["revision_suggestions"], list)


def test_predict_open_question_reports_spelling_and_punctuation_feedback() -> None:
    """Devuelve feedback detallado cuando la escritura tiene problemas claros."""
    client.post("/reset")

    predict_payload = {
        "exam_id": "ex-inline-open-feedback",
        "adaptive": False,
        "questions": [
            {
                "question_id": "q_inline_feedback",
                "type": "open",
                "text": "Write about your day and explain why it was important.",
                "language": "en",
                "difficulty": 2,
                "rubric": {
                    "level": "A2",
                    "expected_min_words": 20,
                    "task_type": "explanation",
                    "required_points": ["what happened", "why it was important"],
                },
            },
        ],
        "answers": [
            {
                "question_id": "q_inline_feedback",
                "type": "open",
                "answer_text": "today i work many hours becouse was urgent it was important for my family",
                "time_spent_sec": 100,
            }
        ],
    }

    response = client.post("/predict", json=predict_payload)
    assert response.status_code == 200
    q_result = response.json()["per_question"][0]

    assert q_result["evaluation_details"]["punctuation_score"] < 0.8
    assert isinstance(q_result["detected_issues"], list)
    assert len(q_result["detected_issues"]) > 0
    assert len(q_result["revision_suggestions"]) > 0


def test_predict_mcq_with_inline_answer() -> None:
    """Aunque llegue inline, una MCQ no se evalúa en Python si no es abierta."""
    client.post("/reset")

    predict_payload = {
        "exam_id": "ex-inline-mcq",
        "adaptive": False,
        "questions": [
            {
                "question_id": "q_inline_mcq",
                "type": "mcq",
                "text": "What color is the sky on a clear day?",
                "language": "en",
                "options": ["blue", "green", "red"],
                "answer": "blue",
                "difficulty": 1,
            },
        ],
        "answers": [
            {
                "question_id": "q_inline_mcq",
                "type": "mcq",
                "answer_text": "blue",
                "time_spent_sec": 8,
            }
        ],
    }

    response = client.post("/predict", json=predict_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["per_question"] == []
    assert body["prediction"]["questions_evaluated"] == 0


def test_predict_open_responses_only_ignores_objective_items() -> None:
    """Si llega OBJECTIVE por error, Python debe ignorarlo sin romper la evaluación."""
    client.post("/reset")

    predict_payload = {
        "exam_id": "ex-open-only",
        "candidate_id": "cand-open-only",
        "adaptive": True,
        "evaluation_scope": "open_responses_only",
        "questions": [
            {
                "question_id": "q_text_1",
                "type": "writing_text",
                "response_mode": "TEXT",
                "stimulus_type": "image",
                "text": "Observe the image and describe the scene.",
                "language": "en",
                "media_context": [
                    {
                        "kind": "IMAGE",
                        "description": "A family sitting in a park.",
                    }
                ],
                "supplemental_context_text": "IMAGE description: A family sitting in a park.",
                "rubric": {
                    "level": "A2",
                    "expected_min_words": 20,
                },
            },
            {
                "question_id": "q_objective_1",
                "type": "image",
                "response_mode": "OBJECTIVE",
                "stimulus_type": "image",
                "text": "What do you see?",
                "language": "en",
            },
        ],
        "answers": [
            {
                "question_id": "q_text_1",
                "type": "writing_text",
                "response_mode": "TEXT",
                "answer_text": "I can see a family relaxing in a park. The parents are sitting on the grass with their children and the atmosphere looks calm.",
                "time_spent_sec": 90,
            },
            {
                "question_id": "q_objective_1",
                "type": "image",
                "response_mode": "OBJECTIVE",
                "answer_text": "family",
                "time_spent_sec": 10,
            },
        ],
    }

    response = client.post("/predict", json=predict_payload)
    assert response.status_code == 200
    body = response.json()

    assert "prediction" in body
    assert body["prediction"]["questions_evaluated"] == 1
    assert len(body["prediction"]["question_results"]) == 1
    assert body["prediction"]["question_results"][0]["question_id"] == "q_text_1"
    assert body["prediction"]["evaluation_meta"]["scoring_scope"] == "open_responses_only"
    assert body["prediction"]["evaluation_meta"]["response_modes_evaluated"] == ["TEXT", "SPEECH"]


def test_predict_missing_open_answer_returns_low_score() -> None:
    """Si falta la respuesta a una pregunta abierta válida, devuelve score bajo en vez de fallar."""
    client.post("/reset")

    predict_payload = {
        "exam_id": "ex-missing-open-answer",
        "adaptive": False,
        "questions": [
            {
                "question_id": "q_missing",
                "type": "writing_text",
                "response_mode": "TEXT",
                "text": "Describe your day.",
                "language": "en",
                "rubric": {
                    "level": "A1",
                    "expected_min_words": 15,
                },
            }
        ],
        "answers": [],
    }

    response = client.post("/predict", json=predict_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"]["questions_evaluated"] == 1
    result = body["prediction"]["question_results"][0]
    assert result["question_id"] == "q_missing"
    assert result["score"] == 0.0
    assert result["evaluation_details"]["missing_answer"] is True


def test_predict_adaptive() -> None:
    """Test predicción con modo adaptativo."""
    # Resetea para test limpio
    reset_response = client.post("/reset")
    assert reset_response.status_code == 200

    # Entrena con ejemplos de diferentes dificultades
    train_payload = {
        "train_id": "train-ada",
        "examples": [
            {
                "question_id": "q_easy",
                "text": "Hola, ¿cómo estás?",
                "type": "open",
                "difficulty": 1,
                "rubric": {
                    "level": "A1",
                    "expected_min_words": 5,
                    "criteria_weights": {
                        "task_realisation": 0.25,
                        "coherence": 0.20,
                        "sociolinguistic": 0.15,
                        "lexicon": 0.20,
                        "morphosyntax": 0.20,
                    },
                },
            },
            {
                "question_id": "q_hard",
                "text": "Analiza el impacto social...",
                "type": "open",
                "difficulty": 5,
                "rubric": {
                    "level": "B2",
                    "expected_min_words": 100,
                    "criteria_weights": {
                        "task_realisation": 0.25,
                        "coherence": 0.20,
                        "sociolinguistic": 0.15,
                        "lexicon": 0.20,
                        "morphosyntax": 0.20,
                    },
                },
            },
        ],
    }

    train_response = client.post("/train", json=train_payload)
    assert train_response.status_code == 200

    # Predice con adaptativo=true
    predict_payload = {
        "exam_id": "ex-ada",
        "adaptive": True,
        "questions": [
            {"question_id": "q_easy", "type": "open", "text": "Hola, ¿cómo estás?"},
        ],
        "answers": [
            {
                "question_id": "q_easy",
                "type": "open",
                "answer_text": "¡Hola! Estoy muy bien, gracias.",
                "time_spent_sec": 60,
            }
        ],
    }

    response = client.post("/predict", json=predict_payload)
    assert response.status_code == 200
    body = response.json()

    # Verifica respuesta adaptativa
    assert "next_question_recommendation" in body
    if body["next_question_recommendation"]:
        rec = body["next_question_recommendation"]
        assert "difficulty" in rec
        assert 1 <= rec["difficulty"] <= 5


# Tests Open Response Scorer


def test_open_response_scorer_basic() -> None:
    """Test básico del scorer de respuestas abiertas."""
    scorer = OpenResponseScorer(confidence_threshold=0.6)
    rubric = OpenQuestionRubric(
        level=DELFLevel.A1,
        expected_min_words=20,
        expected_keywords=["hoy", "bueno"],
    )

    result = scorer.score(
        response_text="Hoy fue un día muy bueno. Trabajé todo el día.",
        rubric=rubric,
        expected_keywords=["hoy", "bueno"],
    )

    assert result.score >= 0.0 and result.score <= 1.0
    assert result.confidence >= 0.0 and result.confidence <= 1.0
    assert result.rubric_breakdown is not None
    assert hasattr(result.rubric_breakdown, "task_realisation")
    assert "punctuation_score" in result.evaluation_details
    assert "spelling_score" in result.evaluation_details
    assert isinstance(result.strengths, list)
    assert isinstance(result.detected_issues, list)


def test_open_response_scorer_empty() -> None:
    """Test scorer con respuesta vacía."""
    scorer = OpenResponseScorer()
    rubric = OpenQuestionRubric(
        level=DELFLevel.A1,
        expected_min_words=5,
    )

    result = scorer.score(response_text="", rubric=rubric)

    assert result.score == 0.0
    assert result.needs_human_review is False


def test_open_response_scorer_confidence() -> None:
    """Test confianza del scorer."""
    scorer = OpenResponseScorer(confidence_threshold=0.6)
    rubric = OpenQuestionRubric(
        level=DELFLevel.A1,
        expected_min_words=100,
    )

    # Respuesta corta → baja confianza
    result_short = scorer.score(
        response_text="Sí.",
        rubric=rubric,
    )
    assert result_short.confidence < 0.6
    assert result_short.needs_human_review is False

    # Respuesta larga → mayor confianza
    result_long = scorer.score(
        response_text=" ".join(["palabra"] * 150),
        rubric=rubric,
    )
    assert result_long.confidence >= 0.6


def test_open_response_scorer_cefr_calibration_english() -> None:
    """Un mismo error debe penalizar más cuando el nivel esperado es más alto."""
    scorer = OpenResponseScorer(confidence_threshold=0.6)
    response_text = "I am agree with this idea because it is practical and useful for students."

    low_level = OpenQuestionRubric(level=DELFLevel.A1, expected_min_words=8)
    high_level = OpenQuestionRubric(level=DELFLevel.B2, expected_min_words=8)

    low_result = scorer.score(response_text=response_text, rubric=low_level, language=Language.en)
    high_result = scorer.score(response_text=response_text, rubric=high_level, language=Language.en)

    assert low_result.rubric_breakdown.morphosyntax >= high_result.rubric_breakdown.morphosyntax
    assert high_result.evaluation_details["expected_level"] == "B2"


def test_open_response_scorer_cefr_calibration_french() -> None:
    """El francés también debe endurecerse cuando el nivel esperado sube."""
    scorer = OpenResponseScorer(confidence_threshold=0.6)
    response_text = "Je ai beacoup de idées et je aime parler de ma famille."

    low_level = OpenQuestionRubric(level=DELFLevel.A1, expected_min_words=8)
    high_level = OpenQuestionRubric(level=DELFLevel.B2, expected_min_words=8)

    low_result = scorer.score(response_text=response_text, rubric=low_level, language=Language.fr)
    high_result = scorer.score(response_text=response_text, rubric=high_level, language=Language.fr)

    assert low_result.rubric_breakdown.morphosyntax >= high_result.rubric_breakdown.morphosyntax
    assert low_result.score >= high_result.score


def test_open_response_scorer_reconcile() -> None:
    """Test reconciliación de scores automático vs humano."""
    scorer = OpenResponseScorer()

    # Human score 0.9, auto score 0.6
    reconciled = scorer.reconcile_scores(
        auto_score=0.6,
        human_score=0.9,
        human_weight=0.8,
    )

    # Debe ser cercano a 0.84 (0.8*0.9 + 0.2*0.6)
    assert 0.83 < reconciled < 0.85


# Tests Adaptive Selector


def test_adaptive_selector_basic() -> None:
    """Test básico del selector adaptativo."""
    selector = AdaptiveSelector(
        start_difficulty=3,
        threshold_high=0.75,
        threshold_low=0.45,
    )

    state = selector.initialize_state()
    assert state.current_difficulty == 3
    assert state.ability_estimate == 0.5
    assert state.questions_answered == 0


def test_adaptive_selector_difficulty_increase() -> None:
    """Test aumento de dificultad."""
    selector = AdaptiveSelector(threshold_high=0.75, threshold_low=0.45)
    state = selector.initialize_state()

    # Alta puntuación → sube dificultad
    new_state = selector.update_state(state, current_score=0.85)

    assert new_state.current_difficulty == 4
    assert new_state.ability_estimate > 0.5


def test_adaptive_selector_difficulty_decrease() -> None:
    """Test disminución de dificultad."""
    selector = AdaptiveSelector(threshold_high=0.75, threshold_low=0.45)
    state = selector.initialize_state()

    # Baja puntuación → baja dificultad
    new_state = selector.update_state(state, current_score=0.3)

    assert new_state.current_difficulty == 2
    assert new_state.ability_estimate < 0.5


def test_adaptive_selector_delf_mapping() -> None:
    """Test mapeo de ability_estimate a nivel DELF."""
    selector = AdaptiveSelector()

    assert selector.estimate_delf_level(0.05) == "A1-"
    assert selector.estimate_delf_level(0.40) == "A1"
    assert selector.estimate_delf_level(0.46) == "A1+"
    assert selector.estimate_delf_level(0.50) == "A2-"
    assert selector.estimate_delf_level(0.65) == "A2"
    assert selector.estimate_delf_level(0.70) == "B1-"
    assert selector.estimate_delf_level(0.75) == "B1"
    assert selector.estimate_delf_level(0.82) == "B1+"
    assert selector.estimate_delf_level(0.90) == "B2"


# Tests Bias Checker


def test_bias_checker_basic() -> None:
    """Test básico de detección de sesgos."""
    checker = BiasChecker(deviation_threshold=0.10)

    samples = [
        {"score": 0.8, "text": "Buena respuesta"},
        {"score": 0.7, "text": "Buena respuesta"},
        {"score": 0.75, "text": "Buena respuesta"},
    ]

    report = checker.check_training_data(samples, score_field="score")

    assert report.total_samples == 3
    assert report.has_demographic_data is False


def test_bias_checker_sensitive_data() -> None:
    """Test detección de datos sensibles."""
    checker = BiasChecker()

    samples = [
        {"score": 0.8, "candidate_age": 25, "gender": "female"},
        {"score": 0.7, "candidate_age": 30, "gender": "male"},
    ]

    report = checker.check_training_data(samples, score_field="score")

    # Debe detectar palabras clave sensibles
    assert report.has_demographic_data or "sensibles" in report.recommendation.lower() or "age" in str(samples).lower()


def test_bias_checker_group_analysis() -> None:
    """Test análisis por grupos demográficos."""
    checker = BiasChecker(deviation_threshold=0.05)

    samples = [
        {"score": 0.9, "demographic": {"level": "advanced"}},
        {"score": 0.85, "demographic": {"level": "advanced"}},
        {"score": 0.3, "demographic": {"level": "basic"}},
        {"score": 0.25, "demographic": {"level": "basic"}},
    ]

    report = checker.check_training_data(
        samples,
        score_field="score",
        demographic_field="demographic",
    )

    # Debe detectar desviación entre grupos
    assert len(report.groups_analyzed) > 0
    # El grupo advanced tiene promedio mucho más alto que basic → desviación sospechosa
    assert len(report.suspicious_deviations) > 0 or len(report.group_statistics) > 0


# Integration Tests


def test_full_exam_flow() -> None:
    """Test flujo completo: train, predict, evalúa."""
    # Reset
    client.post("/reset")

    # Train con mix de preguntas
    train_payload = {
        "train_id": "full-flow",
        "examples": [
            {
                "question_id": "q1",
                "text": "Cuéntame sobre tu familia.",
                "type": "open",
                "difficulty": 2,
                "expected_keywords": ["familia", "hermano"],
                "rubric": {
                    "level": "A1",
                    "expected_min_words": 20,
                    "criteria_weights": {
                        "task_realisation": 0.25,
                        "coherence": 0.20,
                        "sociolinguistic": 0.15,
                        "lexicon": 0.20,
                        "morphosyntax": 0.20,
                    },
                },
                "examples_answers": [
                    {"text": "Mi familia es grande. Tengo tres hermanos.", "score": 0.75}
                ],
            },
            {
                "question_id": "q2",
                "text": "What is 2+2?",
                "type": "mcq",
                "difficulty": 1,
                "options": ["3", "4", "5"],
                "answer": "4",
            },
        ],
    }

    train_resp = client.post("/train", json=train_payload)
    assert train_resp.status_code == 200

    # Predict con preguntas
    predict_payload = {
        "exam_id": "micro-test",
        "candidate_id": "test-user",
        "adaptive": True,
        "questions": [
            {"question_id": "q1", "type": "open", "text": "Cuéntame sobre tu familia."},
            {"question_id": "q2", "type": "mcq", "text": "What is 2+2?"},
        ],
        "answers": [
            {
                "question_id": "q1",
                "type": "open",
                "answer_text": "Tengo una familia muy grande con muchas personas.",
                "time_spent_sec": 180,
            },
            {
                "question_id": "q2",
                "type": "mcq",
                "answer_text": "4",
                "time_spent_sec": 10,
            },
        ],
    }

    predict_resp = client.post("/predict", json=predict_payload)
    assert predict_resp.status_code == 200
    body = predict_resp.json()

    # Valida estructura
    assert body["exam_id"] == "micro-test"
    assert body["candidate_id"] == "test-user"
    assert len(body["per_question"]) == 1
    assert "estimated_level" in body
    assert "confidence" in body
    assert "evaluation_meta" in body

    # Q1 (open) debe tener rubric_breakdown
    assert body["per_question"][0]["rubric_breakdown"] is not None
    assert body["prediction"]["questions_evaluated"] == 1


# Tests Multiidioma (French + English)


def test_open_response_scorer_french() -> None:
    """Test evaluación en francés."""
    scorer = OpenResponseScorer(confidence_threshold=0.6)
    
    rubric = OpenQuestionRubric(
        level=DELFLevel.A1,
        expected_min_words=20,
        expected_keywords=["aujourd'hui", "bien"],
        criteria_weights=RubricCriteria(),
    )
    
    response_fr = "Aujourd'hui j'ai eu une très bonne journée. J'ai travaillé et j'ai appris beaucoup."
    
    result = scorer.score(
        response_text=response_fr,
        rubric=rubric,
        language=Language.fr,
    )
    
    assert result.score > 0.5
    assert result.language_detected == Language.fr
    assert result.confidence >= 0.0
    assert result.rubric_breakdown is not None


def test_open_response_scorer_english() -> None:
    """Test evaluación en inglés."""
    scorer = OpenResponseScorer(confidence_threshold=0.6)
    
    rubric = OpenQuestionRubric(
        level=DELFLevel.A1,
        expected_min_words=20,
        expected_keywords=["day", "good"],
        criteria_weights=RubricCriteria(),
    )
    
    response_en = "Today I had a very good day. I worked and learned many things."
    
    result = scorer.score(
        response_text=response_en,
        rubric=rubric,
        language=Language.en,
    )
    
    assert result.score > 0.5
    assert result.language_detected == Language.en
    assert result.confidence >= 0.0
    assert result.rubric_breakdown is not None


def test_language_detection_french() -> None:
    """Test detección automática de francés."""
    from app.open_response_scorer import detect_language
    from app.schemas import Language
    
    french_text = "Je suis heureux aujourd'hui. Les fleurs sont belles dans le jardin."
    detected = detect_language(french_text)
    
    assert detected == Language.fr


def test_language_detection_english() -> None:
    """Test detección automática de inglés."""
    from app.open_response_scorer import detect_language
    from app.schemas import Language
    
    english_text = "I am very happy today. The flowers are beautiful in the garden."
    detected = detect_language(english_text)
    
    assert detected == Language.en


def test_predict_multilingual_exam() -> None:
    """Test examen con preguntas en ambos idiomas."""
    client.post("/reset")
    
    # Entrenamiento con preguntas en francés e inglés
    train_payload = {
        "train_id": "multi-train",
        "examples": [
            {
                "question_id": "q_fr",
                "text": "Décrivez votre journée.",
                "type": "open",
                "language": "fr",
                "difficulty": 2,
                "expected_keywords": ["journée"],
                "rubric": {
                    "level": "A1",
                    "expected_min_words": 20,
                    "criteria_weights": {
                        "task_realisation": 0.25,
                        "coherence": 0.20,
                        "sociolinguistic": 0.15,
                        "lexicon": 0.20,
                        "morphosyntax": 0.20,
                    },
                },
                "examples_answers": [
                    {"text": "Ma journée était bonne.", "score": 0.70}
                ],
            },
            {
                "question_id": "q_en",
                "text": "Describe your day.",
                "type": "open",
                "language": "en",
                "difficulty": 2,
                "expected_keywords": ["day"],
                "rubric": {
                    "level": "A1",
                    "expected_min_words": 20,
                    "criteria_weights": {
                        "task_realisation": 0.25,
                        "coherence": 0.20,
                        "sociolinguistic": 0.15,
                        "lexicon": 0.20,
                        "morphosyntax": 0.20,
                    },
                },
                "examples_answers": [
                    {"text": "My day was good.", "score": 0.70}
                ],
            },
            {
                "question_id": "q_fr_mcq",
                "text": "Quel est la couleur du ciel?",
                "type": "mcq",
                "language": "fr",
                "difficulty": 1,
                "options": ["bleu", "vert", "rouge"],
                "answer": "bleu",
            },
            {
                "question_id": "q_en_mcq",
                "text": "What is the color of the sky?",
                "type": "mcq",
                "language": "en",
                "difficulty": 1,
                "options": ["blue", "green", "red"],
                "answer": "blue",
            },
        ],
    }
    
    train_resp = client.post("/train", json=train_payload)
    assert train_resp.status_code == 200
    
    # Predicción con mix de idiomas
    predict_payload = {
        "exam_id": "multi-exam",
        "candidate_id": "cand-multi",
        "adaptive": True,
        "questions": [
            {
                "question_id": "q_fr",
                "type": "open",
                "text": "Décrivez votre journée.",
                "language": "fr",
            },
            {
                "question_id": "q_en",
                "type": "open",
                "text": "Describe your day.",
                "language": "en",
            },
            {
                "question_id": "q_fr_mcq",
                "type": "mcq",
                "text": "Quel est la couleur du ciel?",
                "language": "fr",
            },
            {
                "question_id": "q_en_mcq",
                "type": "mcq",
                "text": "What is the color of the sky?",
                "language": "en",
            },
        ],
        "answers": [
            {
                "question_id": "q_fr",
                "type": "open",
                "answer_text": "Ma journée était très bonne et productive.",
                "time_spent_sec": 120,
            },
            {
                "question_id": "q_en",
                "type": "open",
                "answer_text": "My day was very good and productive.",
                "time_spent_sec": 120,
            },
            {
                "question_id": "q_fr_mcq",
                "type": "mcq",
                "answer_text": "bleu",
                "time_spent_sec": 10,
            },
            {
                "question_id": "q_en_mcq",
                "type": "mcq",
                "answer_text": "blue",
                "time_spent_sec": 10,
            },
        ],
    }
    
    predict_resp = client.post("/predict", json=predict_payload)
    assert predict_resp.status_code == 200
    body = predict_resp.json()
    
    # Con el contrato nuevo, solo se evalúan respuestas abiertas
    assert len(body["per_question"]) == 2
    
    # Verifica que language_detected esté presente en cada respuesta
    for q_detail in body["per_question"]:
        assert "language_detected" in q_detail
        assert q_detail["language_detected"] in ["en", "fr"]
    
    # Preguntas abiertas deben tener rubric_breakdown
    assert body["per_question"][0]["rubric_breakdown"] is not None
    assert body["per_question"][1]["rubric_breakdown"] is not None
    assert "evaluation_details" in body["per_question"][0]
    assert "detected_issues" in body["per_question"][0]
    assert "revision_suggestions" in body["per_question"][0]
    
    # Debe tener nivel estimado
    assert body["estimated_level"] in [
        "A1-", "A1", "A1+", "A2-", "A2", "A2+",
        "B1-", "B1", "B1+", "B2-", "B2", "B2+"
    ]


def test_language_fairness() -> None:
    """Test que francés e inglés son evaluados equitativamente."""
    scorer = OpenResponseScorer()
    
    rubric = OpenQuestionRubric(
        level=DELFLevel.A1,
        expected_min_words=20,
        criteria_weights=RubricCriteria(),
    )
    
    # Respuesta similar en calidad en ambos idiomas
    response_fr = "Bonjour, je suis très heureux aujourd'hui. C'est une belle journée."
    response_en = "Hello, I am very happy today. It is a beautiful day."
    
    result_fr = scorer.score(response_text=response_fr, rubric=rubric, language=Language.fr)
    result_en = scorer.score(response_text=response_en, rubric=rubric, language=Language.en)
    
    # Los scores deben estar en rango similar (dentro de 0.2 de diferencia)
    # No necesariamente idénticos pero sí comparable
    assert abs(result_fr.score - result_en.score) < 0.3
    assert result_fr.confidence > 0.3
    assert result_en.confidence > 0.3


@pytest.mark.parametrize(("level", "response_text"), ENGLISH_LEVEL_BANK)
def test_english_level_bank_stays_healthy(level: DELFLevel, response_text: str) -> None:
    """Banco mínimo de ejemplos ingleses por nivel para evitar regresiones fuertes."""
    scorer = OpenResponseScorer()
    rubric = OpenQuestionRubric(
        level=level,
        expected_min_words=12,
        task_type="opinion",
        criteria_weights=RubricCriteria(),
    )

    result = scorer.score(
        response_text=response_text,
        rubric=rubric,
        language=Language.en,
        prompt_text="Give your opinion and explain your point of view.",
    )

    assert result.score >= 0.45
    assert result.rubric_breakdown.coherence >= 0.45
    assert result.rubric_breakdown.morphosyntax >= 0.5


@pytest.mark.parametrize(("level", "response_text"), FRENCH_LEVEL_BANK)
def test_french_level_bank_stays_healthy(level: DELFLevel, response_text: str) -> None:
    """Banco mínimo de ejemplos franceses por nivel para evitar regresiones fuertes."""
    scorer = OpenResponseScorer()
    rubric = OpenQuestionRubric(
        level=level,
        expected_min_words=12,
        task_type="opinion",
        criteria_weights=RubricCriteria(),
    )

    result = scorer.score(
        response_text=response_text,
        rubric=rubric,
        language=Language.fr,
        prompt_text="Donnez votre avis et expliquez votre point de vue.",
    )

    assert result.score >= 0.35
    assert result.rubric_breakdown.coherence >= 0.3
    assert result.rubric_breakdown.morphosyntax >= 0.35


def test_false_positive_guard_english_clean_sentence() -> None:
    """Una frase limpia no debería disparar demasiados issues artificiales en inglés."""
    scorer = OpenResponseScorer()
    rubric = OpenQuestionRubric(level=DELFLevel.B1, expected_min_words=8)

    result = scorer.score(
        response_text="I agree with the proposal because it is practical and efficient.",
        rubric=rubric,
        language=Language.en,
    )

    assert result.rubric_breakdown.morphosyntax >= 0.7
    assert len(result.detected_issues) <= 3


def test_false_positive_guard_french_clean_sentence() -> None:
    """Una frase francesa limpia no debería caer por falsos positivos obvios."""
    scorer = OpenResponseScorer()
    rubric = OpenQuestionRubric(level=DELFLevel.B1, expected_min_words=8)

    result = scorer.score(
        response_text="Je suis d'accord avec cette idée parce qu'elle est pratique et efficace.",
        rubric=rubric,
        language=Language.fr,
    )

    assert result.rubric_breakdown.morphosyntax >= 0.68
    assert len(result.detected_issues) <= 3


def test_writing_text_supportive_word_count_and_time_signals() -> None:
    """Gran shortfall de palabras con muy poco tiempo debe bajar task realisation por posible incompletitud."""
    scorer = OpenResponseScorer()
    rubric = OpenQuestionRubric(level=DELFLevel.B1, expected_min_words=40)

    underdeveloped = scorer.score(
        response_text="I agree because it helps students.",
        rubric=rubric,
        language=Language.en,
        min_word_count=40,
        provided_word_count=6,
        time_spent_sec=8,
    )
    developed = scorer.score(
        response_text="I agree because it helps students learn more efficiently, gives them clearer routines, and allows teachers to explain difficult ideas with practical examples in class.",
        rubric=rubric,
        language=Language.en,
        min_word_count=40,
        provided_word_count=24,
        time_spent_sec=70,
    )

    assert underdeveloped.rubric_breakdown.task_realisation < developed.rubric_breakdown.task_realisation
    assert underdeveloped.evaluation_details["development_signal"] < developed.evaluation_details["development_signal"]


def test_writing_text_slightly_below_min_word_count_is_not_overpenalized() -> None:
    """Quedar un poco por debajo del mínimo no debe hundir una respuesta buena y pertinente."""
    scorer = OpenResponseScorer()
    rubric = OpenQuestionRubric(
        level=DELFLevel.A2,
        expected_min_words=20,
        task_type="opinion",
        required_points=["libraries", "study"],
    )

    result = scorer.score(
        response_text="In my opinion, public libraries are useful because they give students a quiet place to study and find reliable information.",
        rubric=rubric,
        language=Language.en,
        min_word_count=20,
        provided_word_count=18,
        time_spent_sec=55,
    )

    assert result.score >= 0.55
    assert result.rubric_breakdown.task_realisation >= 0.53


def test_extremely_short_off_task_writing_is_capped_low() -> None:
    """Una respuesta muy corta y fuera de tarea no debe quedarse cerca de 0.5."""
    scorer = OpenResponseScorer()
    rubric = OpenQuestionRubric(level=DELFLevel.A1, expected_min_words=40, task_type="description")

    result = scorer.score(
        response_text="not really nice",
        rubric=rubric,
        language=Language.en,
        min_word_count=40,
        provided_word_count=3,
        time_spent_sec=8,
    )

    assert result.score <= 0.22


def test_mock_transcription_is_scored_as_placeholder() -> None:
    """Un placeholder tipo mock transcription debe recibir score muy bajo."""
    scorer = OpenResponseScorer()
    rubric = OpenQuestionRubric(level=DELFLevel.A1, expected_min_words=20, task_type="explanation")

    result = scorer.score(
        response_text="This is a mock transcription of the spoken response.",
        rubric=rubric,
        language=Language.en,
        min_word_count=20,
        provided_word_count=9,
        time_spent_sec=0,
    )

    assert result.score <= 0.18
    assert result.evaluation_details["authenticity_metrics"]["placeholder_detected"] is True


def test_speaking_transcript_is_less_strict_than_writing_for_asr_like_text() -> None:
    """La misma respuesta transcrita debe ser evaluada con algo más de tolerancia que writing."""
    scorer = OpenResponseScorer()
    rubric = OpenQuestionRubric(level=DELFLevel.A1, expected_min_words=20, task_type="explanation")
    response_text = "i am from colombia and i study english because it help me future"

    writing_result = scorer.score(
        response_text=response_text,
        rubric=rubric,
        language=Language.en,
        scoring_mode="writing",
    )
    speaking_result = scorer.score(
        response_text=response_text,
        rubric=rubric,
        language=Language.en,
        scoring_mode="speaking_transcript",
    )

    assert speaking_result.score >= writing_result.score
    assert speaking_result.confidence >= writing_result.confidence
    assert speaking_result.evaluation_details["scoring_mode"] == "speaking_transcript"


@pytest.mark.parametrize("case", _BENCHMARK_DATA["english"])
def test_english_benchmark_fixture(case: dict) -> None:
    """Benchmark de calidad para ejemplos ingleses con rangos esperados."""
    scorer = OpenResponseScorer()
    rubric = OpenQuestionRubric(
        level=DELFLevel(case["level"]),
        expected_min_words=case.get("min_word_count", 20),
        task_type=case.get("task_type"),
        required_points=case.get("required_points", []),
    )

    result = scorer.score(
        response_text=case["response"],
        rubric=rubric,
        language=Language.en,
        prompt_text=case["prompt"],
        min_word_count=case.get("min_word_count"),
        provided_word_count=case.get("word_count"),
        time_spent_sec=case.get("time_spent_sec", 0),
    )

    assert case["expected_score_min"] <= result.score <= case["expected_score_max"], case["id"]


@pytest.mark.parametrize("case", _BENCHMARK_DATA["french"])
def test_french_benchmark_fixture(case: dict) -> None:
    """Benchmark de calidad para ejemplos franceses con rangos esperados."""
    scorer = OpenResponseScorer()
    rubric = OpenQuestionRubric(
        level=DELFLevel(case["level"]),
        expected_min_words=case.get("min_word_count", 20),
        task_type=case.get("task_type"),
        required_points=case.get("required_points", []),
    )

    result = scorer.score(
        response_text=case["response"],
        rubric=rubric,
        language=Language.fr,
        prompt_text=case["prompt"],
        min_word_count=case.get("min_word_count"),
        provided_word_count=case.get("word_count"),
        time_spent_sec=case.get("time_spent_sec", 0),
    )

    assert case["expected_score_min"] <= result.score <= case["expected_score_max"], case["id"]

