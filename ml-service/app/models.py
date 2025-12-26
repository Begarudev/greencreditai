from pydantic import BaseModel
from typing import Optional, Dict, List, Any

class SDGScores(BaseModel):
    sdg7_cleanEnergy: float
    sdg8_decentWork: float
    sdg9_innovation: float
    sdg12_responsibleConsumption: float
    sdg13_climateAction: float

class SMEData(BaseModel):
    # Basic info
    name: str
    industry: str
    country: str
    region: str
    employeeCount: int
    yearEstablished: int
    
    # Financial metrics
    annualRevenue: float
    revenueGrowthRate: float
    debtToEquityRatio: float
    currentRatio: float
    profitMargin: float
    cashFlowScore: float
    
    # Payment history
    paymentHistoryScore: float
    averagePaymentDelayDays: float
    defaultHistory: bool
    
    # Sustainability metrics
    carbonFootprintTons: float
    energyEfficiencyScore: float
    wasteReductionScore: float
    waterUsageScore: float
    renewableEnergyPercent: float
    
    # SDG scores
    sdgScores: SDGScores
    
    # Alternative data (optional)
    mobilePaymentScore: Optional[float] = None
    utilityPaymentScore: Optional[float] = None
    socialMediaPresenceScore: Optional[float] = None
    communityImpactScore: Optional[float] = None

class ShapValue(BaseModel):
    feature: str
    value: float
    impact: float
    category: str  # "financial", "sustainability", or "alternative"

class FeatureImportance(BaseModel):
    feature: str
    importance: float

class PredictionResponse(BaseModel):
    financialScore: float
    sustainabilityScore: float
    shapValues: List[ShapValue]
    featureImportance: List[FeatureImportance]

class ExplanationRequest(BaseModel):
    smeData: Dict[str, Any]
    financialScore: float
    sustainabilityScore: float

class ExplanationResponse(BaseModel):
    shapValues: List[ShapValue]
    featureImportance: List[FeatureImportance]

class HealthResponse(BaseModel):
    status: str
    model_version: str
    models_loaded: Dict[str, bool]
