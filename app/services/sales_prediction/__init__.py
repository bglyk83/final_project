"""
Sales Prediction Service - Practical Sales Prediction Model 통합
기존 기능과 충돌하지 않도록 독립적으로 구성
"""

from .model import PredictProductModel
from .predictor import PredictionService

__all__ = ['PredictProductModel', 'PredictionService']
