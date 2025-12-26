"""
GreenCredit AI - ML Scoring Service
FastAPI backend for credit scoring and explainability
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from .models import (
    SMEData,
    PredictionResponse,
    ExplanationRequest,
    ExplanationResponse,
    HealthResponse,
    ShapValue,
    FeatureImportance,
)
from .scoring import get_scoring_engine, CreditScoringEngine


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Initialize scoring engine
    print("Initializing Credit Scoring Engine...")
    engine = get_scoring_engine()
    print(f"Scoring Engine ready (version: {engine.model_version})")
    yield
    # Shutdown
    print("Shutting down ML Service...")


app = FastAPI(
    title="GreenCredit AI - ML Service",
    description="Multi-agent sustainable credit scoring ML backend",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for Railway/Docker"""
    engine = get_scoring_engine()
    return HealthResponse(
        status="healthy",
        model_version=engine.model_version,
        models_loaded={
            "financial": engine.financial_model is not None,
            "sustainability": engine.sustainability_model is not None,
        }
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_credit_score(sme_data: SMEData):
    """
    Generate credit scores for an SME
    
    Returns:
    - financialScore: 0-100 (higher = lower risk)
    - sustainabilityScore: 0-100 (higher = better ESG)
    - shapValues: Feature impact explanations
    - featureImportance: Global feature importance
    """
    try:
        engine = get_scoring_engine()
        
        # Convert Pydantic model to dict
        data_dict = sme_data.model_dump()
        
        # Get predictions
        result = engine.predict(data_dict)
        
        return PredictionResponse(
            financialScore=result["financialScore"],
            sustainabilityScore=result["sustainabilityScore"],
            shapValues=[
                ShapValue(**sv) for sv in result["shapValues"]
            ],
            featureImportance=[
                FeatureImportance(**fi) for fi in result["featureImportance"]
            ]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain", response_model=ExplanationResponse)
async def explain_prediction(request: ExplanationRequest):
    """
    Generate detailed SHAP explanations for a prediction
    
    Use this after getting scores to get detailed feature breakdowns.
    """
    try:
        engine = get_scoring_engine()
        
        result = engine.explain(
            request.smeData,
            request.financialScore,
            request.sustainabilityScore
        )
        
        return ExplanationResponse(
            shapValues=[
                ShapValue(**sv) for sv in result["shapValues"]
            ],
            featureImportance=[
                FeatureImportance(**fi) for fi in result["featureImportance"]
            ]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    """Root endpoint with service info"""
    return {
        "service": "GreenCredit AI ML Service",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST)",
            "explain": "/explain (POST)",
            "docs": "/docs"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
