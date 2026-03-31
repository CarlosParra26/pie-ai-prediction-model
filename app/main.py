from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException
from .model import MODEL_PATH, OnlineExamModel
from .schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    TrainRequest,
    TrainResponse,
)

app = FastAPI(
    title="Language Exam Online Trainer (Adaptive)",
    version="1.0.0",
    description="API para evaluación adaptativa de exámenes DELF con preguntas abiertas y cerradas.",
)
logger = logging.getLogger(__name__)
model = OnlineExamModel()
model.load()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Verifica el estado de la API y el modelo."""
    return HealthResponse(
        status="ok",
        model_version=model.version,
        trained_samples=model.trained_samples,
        initialized=model.initialized,
    )


@app.get("/version")
def version() -> dict:
    """Retorna información de versión del modelo."""
    return {
        "model_version": model.version,
        "trained_samples": model.trained_samples,
        "api_version": "2.0.0",
        "features": [
            "adaptive_testing",
            "open_questions",
            "single_choice",
            "fill_blank",
            "ordering",
            "image_questions",
            "speaking_record_architecture",
            "delf_rubrics",
            "bias_checking",
        ],
    }


def _build_backend_prediction_payload(response: PredictResponse) -> dict:
    response_dict = response.model_dump(mode="json")
    question_results = []
    for item in response_dict["per_question"]:
        rubric = item.get("rubric_breakdown") or {}
        question_results.append(
            {
                "question_id": item["question_id"],
                "question_type": str(item["type"]).upper(),
                "score": item["score"],
                "max_score": item.get("max_score", 1.0),
                "explanation": item.get("explanation", ""),
                "confidence": item.get("confidence", 0.0),
                "needs_human_review": item.get("needs_human_review", False),
                "language_detected": item.get("language_detected"),
                "rubric_breakdown": {
                    "task_completion": rubric.get("task_realisation"),
                    "grammar": rubric.get("morphosyntax"),
                    "vocabulary": rubric.get("lexicon"),
                    "coherence": rubric.get("coherence"),
                    "sociolinguistic": rubric.get("sociolinguistic"),
                },
                "detected_issues": item.get("detected_issues", []),
                "strengths": item.get("strengths", []),
                "revision_suggestions": item.get("revision_suggestions", []),
                "evaluation_details": item.get("evaluation_details", {}),
            }
        )

    evaluation_meta = dict(response_dict.get("evaluation_meta", {}))
    response_modes_evaluated = evaluation_meta.get("response_modes_evaluated")
    if isinstance(response_modes_evaluated, str):
        evaluation_meta["response_modes_evaluated"] = [
            item for item in response_modes_evaluated.split(",") if item
        ]
    prediction = {
        "estimated_level": response_dict["estimated_level"],
        "confidence": response_dict["confidence"],
        "overall_avg": float(evaluation_meta.get("overall_avg", 0.0)),
        "writing_avg": float(evaluation_meta.get("writing_avg", 0.0)),
        "level_score": float(evaluation_meta.get("level_score", 0.0)),
        "model_version": evaluation_meta.get("model_version"),
        "adaptive_mode": evaluation_meta.get("adaptive_mode") == "True",
        "questions_evaluated": int(evaluation_meta.get("questions_evaluated", len(question_results))),
        "question_results": question_results,
        "evaluation_meta": evaluation_meta,
    }
    return {
        **response_dict,
        "prediction": prediction,
    }


@app.post("/predict")
def predict(payload: PredictRequest) -> dict:
    """
    Endpoint principal de predicción/evaluación adaptativa.
    
    Soporta:
    - Preguntas abiertas (open) y de opción múltiple (mcq)
    - Evaluación con criterios DELF
    - Modo adaptativo que ajusta dificultad según desempeño
    - Revisión humana cuando confianza es baja
    
    Returns:
        PredictResponse con desglose por pregunta, nivel estimado, y recomendación adaptativa.
    """
    try:
        response = model.predict_adaptive(payload)
        backend_payload = _build_backend_prediction_payload(response)
        return backend_payload
    except Exception as exc:
        logger.exception("Error while processing /predict")
        raise HTTPException(
            status_code=400,
            detail=f"Error en predicción: {str(exc)}",
        ) from exc


@app.post("/train", response_model=TrainResponse)
def train(payload: TrainRequest) -> TrainResponse:
    """
    Endpoint de entrenamiento con ejemplos de preguntas.
    
    Acepta:
    - Preguntas abiertas con rúbricas DELF
    - Preguntas de opción múltiple
    - Ejemplos de respuestas para referencia
    - Metadata sobre el corpus de entrenamiento
    
    Realiza:
    - Validación de estructuras
    - Análisis de sesgos
    - Almacenamiento de ejemplos para evaluación
    
    Returns:
        TrainResponse con información del entrenamiento.
    """
    try:
        response = model.train_from_request(payload)
        model.save(MODEL_PATH)
        return response
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Training failed: {exc}",
        ) from exc


@app.post("/save")
def save_model() -> dict:
    """Guarda el modelo a disco."""
    try:
        path = model.save(MODEL_PATH)
        return {
            "saved": True,
            "path": str(path),
            "version": model.version,
            "trained_samples": model.trained_samples,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Save failed: {exc}",
        ) from exc


@app.post("/load")
def load_model() -> dict:
    """Carga el modelo desde disco."""
    try:
        loaded = model.load(MODEL_PATH)
        return {
            "loaded": loaded,
            "path": str(MODEL_PATH),
            "version": model.version if loaded else "not-loaded",
            "trained_samples": model.trained_samples if loaded else 0,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Load failed: {exc}",
        ) from exc


@app.post("/reset")
def reset_model(delete_saved_file: bool = False) -> dict:
    """Resetea el modelo a estado inicial."""
    try:
        model.reset()
        deleted = False
        if delete_saved_file and MODEL_PATH.exists():
            MODEL_PATH.unlink()
            deleted = True
        return {
            "reset": True,
            "deleted_saved_file": deleted,
            "version": model.version,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Reset failed: {exc}",
        ) from exc


@app.get("/info")
def info() -> dict:
    """Retorna información detallada del modelo y estado."""
    return {
        "version": model.version,
        "trained_samples": model.trained_samples,
        "initialized": model.initialized,
        "questions_in_pool": len(model.question_pool),
        "training_sessions": len(model.training_history),
        "features": {
            "adaptive_testing": True,
            "open_questions_writing_text": True,
            "single_choice_mcq": True,
            "fill_blank": True,
            "ordering": True,
            "image_questions": True,
            "speaking_record_architecture": True,
            "audio_future": True,
            "video_future": True,
            "delf_rubrics": True,
            "bias_checking": True,
            "human_review": False,
        },
        "recent_training": model.training_history[-3:] if model.training_history else [],
    }

