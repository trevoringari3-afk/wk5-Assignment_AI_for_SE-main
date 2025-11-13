"""
FastAPI application for AI Development Workflow Assignment
Provides REST API endpoints for patient readmission and student dropout predictions.
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field, validator
import uvicorn

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Development Workflow API",
    description="Predictive models for patient readmission and student dropout risk",
    version="1.0.0"
)

# Load models on startup
models = {}
try:
    models['healthcare'] = joblib.load("models/model.pkl")
    logger.info("Healthcare model loaded successfully")
except Exception as e:
    logger.warning(f"Could not load healthcare model: {e}")

try:
    models['student'] = joblib.load("models/student_model.pkl")
    logger.info("Student model loaded successfully")
except Exception as e:
    logger.warning(f"Could not load student model: {e}")


# Pydantic models for request/response
class PatientData(BaseModel):
    age: int = Field(..., ge=18, le=100, description="Patient age")
    gender: str = Field(..., regex="^(M|F)$", description="Gender (M or F)")
    prior_admissions: int = Field(..., ge=0, le=10, description="Number of prior admissions")
    comorbidity_score: int = Field(..., ge=0, le=10, description="Comorbidity score")
    length_of_stay: int = Field(..., ge=1, le=50, description="Length of stay in days")


class StudentData(BaseModel):
    age: int = Field(..., ge=18, le=30, description="Student age")
    gender: str = Field(..., regex="^(M|F)$", description="Gender (M or F)")
    gpa: float = Field(..., ge=0.0, le=4.0, description="Grade Point Average")
    attendance_rate: float = Field(..., ge=0.0, le=1.0, description="Attendance rate")
    study_hours_week: int = Field(..., ge=0, le=100, description="Study hours per week")
    family_income: str = Field(..., regex="^(Low|Medium|High)$", description="Family income level")
    parental_education: str = Field(..., regex="^(High School|Bachelor|Master|PhD)$", description="Parental education")
    extracurricular_activities: int = Field(..., ge=0, le=10, description="Number of extracurricular activities")
    previous_failures: int = Field(..., ge=0, le=5, description="Number of previous failures")


class PredictionResponse(BaseModel):
    prediction_probability: float = Field(..., ge=0.0, le=1.0, description="Probability of positive outcome")
    risk_level: str = Field(..., description="Risk categorization")
    model_version: str = Field(..., description="Model version used")


class BatchPredictionRequest(BaseModel):
    data: List[Dict]  # List of dictionaries containing the features


class HealthResponse(BaseModel):
    status: str
    models_loaded: Dict[str, bool]
    version: str


@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        models_loaded={
            "healthcare": "healthcare" in models,
            "student": "student" in models
        },
        version="1.0.0"
    )


@app.post("/predict/healthcare", response_model=PredictionResponse)
async def predict_healthcare(patient: PatientData):
    """Predict patient readmission risk."""
    if "healthcare" not in models:
        raise HTTPException(status_code=503, detail="Healthcare model not available")

    try:
        # Convert to DataFrame
        df = pd.DataFrame([patient.dict()])

        # Make prediction
        proba = models['healthcare'].predict_proba(df)[:, 1][0]

        # Determine risk level
        if proba >= 0.7:
            risk_level = "High Risk"
        elif proba >= 0.4:
            risk_level = "Medium Risk"
        else:
            risk_level = "Low Risk"

        logger.info(f"Healthcare prediction made: {proba:.3f} ({risk_level})")

        return PredictionResponse(
            prediction_probability=round(proba, 4),
            risk_level=risk_level,
            model_version="1.0.0"
        )

    except Exception as e:
        logger.error(f"Error in healthcare prediction: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


@app.post("/predict/student", response_model=PredictionResponse)
async def predict_student(student: StudentData):
    """Predict student dropout risk."""
    if "student" not in models:
        raise HTTPException(status_code=503, detail="Student model not available")

    try:
        # Convert to DataFrame
        df = pd.DataFrame([student.dict()])

        # Make prediction
        proba = models['student'].predict_proba(df)[:, 1][0]

        # Determine risk level
        if proba >= 0.7:
            risk_level = "High Risk"
        elif proba >= 0.4:
            risk_level = "Medium Risk"
        else:
            risk_level = "Low Risk"

        logger.info(f"Student prediction made: {proba:.3f} ({risk_level})")

        return PredictionResponse(
            prediction_probability=round(proba, 4),
            risk_level=risk_level,
            model_version="1.0.0"
        )

    except Exception as e:
        logger.error(f"Error in student prediction: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


@app.post("/predict/healthcare/batch")
async def predict_healthcare_batch(request: BatchPredictionRequest):
    """Batch prediction for healthcare data."""
    if "healthcare" not in models:
        raise HTTPException(status_code=503, detail="Healthcare model not available")

    try:
        df = pd.DataFrame(request.data)
        probas = models['healthcare'].predict_proba(df)[:, 1]

        results = []
        for proba in probas:
            if proba >= 0.7:
                risk_level = "High Risk"
            elif proba >= 0.4:
                risk_level = "Medium Risk"
            else:
                risk_level = "Low Risk"

            results.append({
                "prediction_probability": round(proba, 4),
                "risk_level": risk_level,
                "model_version": "1.0.0"
            })

        logger.info(f"Healthcare batch prediction completed for {len(results)} samples")
        return {"predictions": results}

    except Exception as e:
        logger.error(f"Error in healthcare batch prediction: {e}")
        raise HTTPException(status_code=500, detail="Batch prediction failed")


@app.post("/predict/student/batch")
async def predict_student_batch(request: BatchPredictionRequest):
    """Batch prediction for student data."""
    if "student" not in models:
        raise HTTPException(status_code=503, detail="Student model not available")

    try:
        df = pd.DataFrame(request.data)
        probas = models['student'].predict_proba(df)[:, 1]

        results = []
        for proba in probas:
            if proba >= 0.7:
                risk_level = "High Risk"
            elif proba >= 0.4:
                risk_level = "Medium Risk"
            else:
                risk_level = "Low Risk"

            results.append({
                "prediction_probability": round(proba, 4),
                "risk_level": risk_level,
                "model_version": "1.0.0"
            })

        logger.info(f"Student batch prediction completed for {len(results)} samples")
        return {"predictions": results}

    except Exception as e:
        logger.error(f"Error in student batch prediction: {e}")
        raise HTTPException(status_code=500, detail="Batch prediction failed")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)