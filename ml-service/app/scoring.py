"""
ML Scoring Engine for GreenCredit AI
Implements dual scoring: Financial Risk + Sustainability Impact
"""

import numpy as np
import pickle
import os
from typing import Dict, List, Tuple, Any
from pathlib import Path

# Try to import ML libraries, fall back to rule-based if not available
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class CreditScoringEngine:
    """
    Dual-scoring engine combining:
    1. Financial Risk Score (XGBoost or rule-based fallback)
    2. Sustainability Impact Score (weighted feature combination)
    """
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.financial_model = None
        self.sustainability_model = None
        self.financial_explainer = None
        self.sustainability_explainer = None
        self.model_version = "v1.0.0"
        
        # Feature definitions
        self.financial_features = [
            "paymentHistoryScore",
            "cashFlowScore", 
            "debtToEquityRatio",
            "currentRatio",
            "profitMargin",
            "revenueGrowthRate",
            "averagePaymentDelayDays",
            "defaultHistory",
        ]
        
        self.sustainability_features = [
            "energyEfficiencyScore",
            "wasteReductionScore",
            "waterUsageScore",
            "renewableEnergyPercent",
            "carbonFootprintTons",
            "sdg7_cleanEnergy",
            "sdg8_decentWork",
            "sdg9_innovation",
            "sdg12_responsibleConsumption",
            "sdg13_climateAction",
        ]
        
        self.alternative_features = [
            "mobilePaymentScore",
            "utilityPaymentScore",
            "socialMediaPresenceScore",
            "communityImpactScore",
        ]
        
        # Feature importance weights (learned or predefined)
        self.financial_weights = {
            "paymentHistoryScore": 0.22,
            "cashFlowScore": 0.18,
            "debtToEquityRatio": 0.15,
            "currentRatio": 0.12,
            "profitMargin": 0.12,
            "revenueGrowthRate": 0.10,
            "averagePaymentDelayDays": 0.06,
            "defaultHistory": 0.05,
        }
        
        self.sustainability_weights = {
            "energyEfficiencyScore": 0.15,
            "renewableEnergyPercent": 0.15,
            "carbonFootprintTons": 0.12,
            "wasteReductionScore": 0.10,
            "waterUsageScore": 0.08,
            "sdg13_climateAction": 0.12,
            "sdg7_cleanEnergy": 0.10,
            "sdg12_responsibleConsumption": 0.08,
            "sdg8_decentWork": 0.05,
            "sdg9_innovation": 0.05,
        }
        
        # Try to load trained models
        self._load_models()
    
    def _load_models(self):
        """Load pre-trained models if available"""
        financial_path = self.models_dir / "financial_model.pkl"
        sustainability_path = self.models_dir / "sustainability_model.pkl"
        
        if financial_path.exists() and XGBOOST_AVAILABLE:
            try:
                with open(financial_path, "rb") as f:
                    self.financial_model = pickle.load(f)
                print("Loaded financial model from disk")
            except Exception as e:
                print(f"Could not load financial model: {e}")
        
        if sustainability_path.exists() and XGBOOST_AVAILABLE:
            try:
                with open(sustainability_path, "rb") as f:
                    self.sustainability_model = pickle.load(f)
                print("Loaded sustainability model from disk")
            except Exception as e:
                print(f"Could not load sustainability model: {e}")
    
    def _extract_features(self, sme_data: Dict[str, Any]) -> Tuple[Dict, Dict, Dict]:
        """Extract feature dictionaries from SME data"""
        
        # Flatten SDG scores
        sdg_scores = sme_data.get("sdgScores", {})
        if hasattr(sdg_scores, "dict"):
            sdg_scores = sdg_scores.dict() if hasattr(sdg_scores, "dict") else dict(sdg_scores)
        elif hasattr(sdg_scores, "model_dump"):
            sdg_scores = sdg_scores.model_dump()
        
        financial = {
            "paymentHistoryScore": sme_data.get("paymentHistoryScore", 50),
            "cashFlowScore": sme_data.get("cashFlowScore", 50),
            "debtToEquityRatio": sme_data.get("debtToEquityRatio", 1.0),
            "currentRatio": sme_data.get("currentRatio", 1.0),
            "profitMargin": sme_data.get("profitMargin", 5.0),
            "revenueGrowthRate": sme_data.get("revenueGrowthRate", 0.0),
            "averagePaymentDelayDays": sme_data.get("averagePaymentDelayDays", 0),
            "defaultHistory": 1 if sme_data.get("defaultHistory", False) else 0,
        }
        
        sustainability = {
            "energyEfficiencyScore": sme_data.get("energyEfficiencyScore", 50),
            "wasteReductionScore": sme_data.get("wasteReductionScore", 50),
            "waterUsageScore": sme_data.get("waterUsageScore", 50),
            "renewableEnergyPercent": sme_data.get("renewableEnergyPercent", 0),
            "carbonFootprintTons": sme_data.get("carbonFootprintTons", 100),
            "sdg7_cleanEnergy": sdg_scores.get("sdg7_cleanEnergy", 50),
            "sdg8_decentWork": sdg_scores.get("sdg8_decentWork", 50),
            "sdg9_innovation": sdg_scores.get("sdg9_innovation", 50),
            "sdg12_responsibleConsumption": sdg_scores.get("sdg12_responsibleConsumption", 50),
            "sdg13_climateAction": sdg_scores.get("sdg13_climateAction", 50),
        }
        
        alternative = {
            "mobilePaymentScore": sme_data.get("mobilePaymentScore"),
            "utilityPaymentScore": sme_data.get("utilityPaymentScore"),
            "socialMediaPresenceScore": sme_data.get("socialMediaPresenceScore"),
            "communityImpactScore": sme_data.get("communityImpactScore"),
        }
        
        return financial, sustainability, alternative
    
    def _calculate_financial_score(self, features: Dict[str, Any]) -> float:
        """Calculate financial risk score (0-100, higher = better)"""
        
        if self.financial_model is not None:
            # Use trained model
            X = np.array([[features[f] for f in self.financial_features]])
            score = float(self.financial_model.predict(X)[0])
        else:
            # Rule-based scoring
            score = 0.0
            
            # Payment history (0-100) - direct mapping
            score += features["paymentHistoryScore"] * self.financial_weights["paymentHistoryScore"]
            
            # Cash flow score (0-100) - direct mapping
            score += features["cashFlowScore"] * self.financial_weights["cashFlowScore"]
            
            # Debt to equity - lower is better (0-3 range typical)
            debt_score = max(0, 100 - features["debtToEquityRatio"] * 30)
            score += debt_score * self.financial_weights["debtToEquityRatio"]
            
            # Current ratio - 1.5-2.0 is ideal
            current_score = min(100, max(0, features["currentRatio"] * 50))
            score += current_score * self.financial_weights["currentRatio"]
            
            # Profit margin - scale to 0-100
            profit_score = min(100, max(0, (features["profitMargin"] + 10) * 3))
            score += profit_score * self.financial_weights["profitMargin"]
            
            # Revenue growth - scale to 0-100
            growth_score = min(100, max(0, (features["revenueGrowthRate"] + 20) * 2))
            score += growth_score * self.financial_weights["revenueGrowthRate"]
            
            # Payment delay - lower is better
            delay_score = max(0, 100 - features["averagePaymentDelayDays"] * 3)
            score += delay_score * self.financial_weights["averagePaymentDelayDays"]
            
            # Default history penalty
            if features["defaultHistory"]:
                score -= 15
        
        return max(0, min(100, score))
    
    def _calculate_sustainability_score(self, features: Dict[str, Any]) -> float:
        """Calculate sustainability impact score (0-100, higher = better)"""
        
        if self.sustainability_model is not None:
            # Use trained model
            X = np.array([[features[f] for f in self.sustainability_features]])
            score = float(self.sustainability_model.predict(X)[0])
        else:
            # Rule-based scoring
            score = 0.0
            
            # Direct scores (0-100)
            score += features["energyEfficiencyScore"] * self.sustainability_weights["energyEfficiencyScore"]
            score += features["wasteReductionScore"] * self.sustainability_weights["wasteReductionScore"]
            score += features["waterUsageScore"] * self.sustainability_weights["waterUsageScore"]
            
            # Renewable energy (0-100%)
            score += features["renewableEnergyPercent"] * self.sustainability_weights["renewableEnergyPercent"]
            
            # Carbon footprint - lower is better (invert score)
            carbon_score = max(0, 100 - features["carbonFootprintTons"] * 0.5)
            score += carbon_score * self.sustainability_weights["carbonFootprintTons"]
            
            # SDG scores (0-100 each)
            score += features["sdg7_cleanEnergy"] * self.sustainability_weights["sdg7_cleanEnergy"]
            score += features["sdg8_decentWork"] * self.sustainability_weights["sdg8_decentWork"]
            score += features["sdg9_innovation"] * self.sustainability_weights["sdg9_innovation"]
            score += features["sdg12_responsibleConsumption"] * self.sustainability_weights["sdg12_responsibleConsumption"]
            score += features["sdg13_climateAction"] * self.sustainability_weights["sdg13_climateAction"]
        
        return max(0, min(100, score))
    
    def _calculate_shap_values(
        self, 
        financial_features: Dict, 
        sustainability_features: Dict,
        financial_score: float,
        sustainability_score: float
    ) -> List[Dict]:
        """Calculate SHAP-like feature importance values"""
        
        shap_values = []
        
        # Financial features
        baseline_financial = 50  # Average expected score
        for feature, weight in self.financial_weights.items():
            value = financial_features.get(feature, 50)
            
            # Calculate impact relative to baseline
            if feature == "debtToEquityRatio":
                normalized = max(0, 100 - value * 30)
                impact = (normalized - 50) * weight
            elif feature == "averagePaymentDelayDays":
                normalized = max(0, 100 - value * 3)
                impact = (normalized - 50) * weight
            elif feature == "defaultHistory":
                impact = -15 * weight if value else 0
            elif feature == "profitMargin":
                normalized = min(100, max(0, (value + 10) * 3))
                impact = (normalized - 50) * weight
            elif feature == "revenueGrowthRate":
                normalized = min(100, max(0, (value + 20) * 2))
                impact = (normalized - 50) * weight
            else:
                impact = (value - 50) * weight
            
            shap_values.append({
                "feature": feature,
                "value": float(value),
                "impact": float(impact),
                "category": "financial"
            })
        
        # Sustainability features
        for feature, weight in self.sustainability_weights.items():
            value = sustainability_features.get(feature, 50)
            
            if feature == "carbonFootprintTons":
                normalized = max(0, 100 - value * 0.5)
                impact = (normalized - 50) * weight
            else:
                impact = (value - 50) * weight
            
            shap_values.append({
                "feature": feature,
                "value": float(value),
                "impact": float(impact),
                "category": "sustainability"
            })
        
        # Sort by absolute impact
        shap_values.sort(key=lambda x: abs(x["impact"]), reverse=True)
        
        return shap_values
    
    def _get_feature_importance(self) -> List[Dict]:
        """Get global feature importance"""
        
        all_weights = {}
        all_weights.update({k: (v, "financial") for k, v in self.financial_weights.items()})
        all_weights.update({k: (v * 0.8, "sustainability") for k, v in self.sustainability_weights.items()})  # Scale sustainability slightly
        
        importance = [
            {"feature": k, "importance": float(v[0])}
            for k, v in sorted(all_weights.items(), key=lambda x: x[1][0], reverse=True)
        ]
        
        return importance[:10]  # Top 10
    
    def predict(self, sme_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate credit scores and explanations for an SME
        
        Returns:
            Dict with financialScore, sustainabilityScore, shapValues, featureImportance
        """
        
        # Extract features
        financial_features, sustainability_features, alternative_features = \
            self._extract_features(sme_data)
        
        # Calculate scores
        financial_score = self._calculate_financial_score(financial_features)
        sustainability_score = self._calculate_sustainability_score(sustainability_features)
        
        # Incorporate alternative data if available
        if alternative_features.get("mobilePaymentScore") is not None:
            alt_score = (
                alternative_features.get("mobilePaymentScore", 50) * 0.4 +
                alternative_features.get("utilityPaymentScore", 50) * 0.4 +
                alternative_features.get("communityImpactScore", 50) * 0.2
            )
            # Blend with financial score (10% weight for alternative data)
            financial_score = financial_score * 0.9 + alt_score * 0.1
        
        # Calculate SHAP values
        shap_values = self._calculate_shap_values(
            financial_features,
            sustainability_features,
            financial_score,
            sustainability_score
        )
        
        # Get feature importance
        feature_importance = self._get_feature_importance()
        
        return {
            "financialScore": round(financial_score, 1),
            "sustainabilityScore": round(sustainability_score, 1),
            "shapValues": shap_values,
            "featureImportance": feature_importance
        }
    
    def explain(self, sme_data: Dict[str, Any], financial_score: float, sustainability_score: float) -> Dict[str, Any]:
        """Generate detailed SHAP explanation"""
        
        financial_features, sustainability_features, _ = self._extract_features(sme_data)
        
        shap_values = self._calculate_shap_values(
            financial_features,
            sustainability_features,
            financial_score,
            sustainability_score
        )
        
        feature_importance = self._get_feature_importance()
        
        return {
            "shapValues": shap_values,
            "featureImportance": feature_importance
        }


# Singleton instance
_engine = None

def get_scoring_engine() -> CreditScoringEngine:
    """Get or create scoring engine singleton"""
    global _engine
    if _engine is None:
        _engine = CreditScoringEngine()
    return _engine
