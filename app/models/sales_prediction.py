"""
Sales Prediction Models - Pydantic 모델 정의
기존 기능과 충돌하지 않도록 독립적으로 구성
"""

from pydantic import BaseModel
from typing import Dict, Any, Optional, List

class PredictionResponse(BaseModel):
    """예측 응답 모델"""
    success: bool
    data: Optional[Dict[str, Any]] = None
    message: str

class ModelStatusResponse(BaseModel):
    """모델 상태 응답 모델"""
    model_loaded: bool
    status: str
    details: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
