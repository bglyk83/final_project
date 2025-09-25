"""
Predict Product Model - Practical Sales Prediction Model 통합
기존 기능과 충돌하지 않도록 독립적으로 구성
"""

import os
import pickle
import xgboost as xgb
from pathlib import Path
from typing import Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')

class PredictProductModel:
    """제품 예측 모델 서비스 - 싱글톤 패턴"""
    _instance = None
    _model = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self._initialized = True
            self._setup_file_mapping()
            self._model = None
            self._metadata_predictor = None
            self._sales_predictor = None
            self._encoders = None
            self._clip_embeddings = None
            self._image_embeddings = None
            self._sentiment_data = None
            
            # 데이터 경로 설정
            self.data_path = Path(__file__).parent.parent.parent / "img_search"
    
    def _setup_file_mapping(self):
        """파일명 매핑 설정"""
        self.file_mapping = {
            'predict_product_model_metadata_predictors.pkl': 
                'batch_optimized_sales_prediction_model_metadata_predictors.pkl',
            'predict_product_model_sales_xgb.json': 
                'batch_optimized_sales_prediction_model_sales_xgb.json',
            'predict_product_model_sales_rf.pkl': 
                'batch_optimized_sales_prediction_model_sales_rf.pkl',
            'predict_product_model_encoders.pkl': 
                'batch_optimized_sales_prediction_model_encoders.pkl'
        }
    
    def get_actual_file_path(self, expected_filename: str, base_path: str) -> str:
        """예상 파일명을 실제 파일명으로 매핑"""
        actual_filename = self.file_mapping.get(expected_filename, expected_filename)
        return os.path.join(base_path, actual_filename)
    
    def load_model(self) -> bool:
        """모델 로드"""
        try:
            # 경로 설정
            data_path = Path(__file__).parent.parent.parent / "img_search"
            predict_path = data_path / "predict"
            
            if not predict_path.exists():
                print("⚠️ predict 폴더가 없습니다.")
                return False
            
            # 메타데이터 예측 모델들 로드
            metadata_path = self.get_actual_file_path(
                "predict_product_model_metadata_predictors.pkl", str(predict_path)
            )
            if os.path.exists(metadata_path):
                with open(metadata_path, 'rb') as f:
                    self._metadata_predictor = pickle.load(f)
                print("✅ 메타데이터 예측 모델 로드 완료")
            else:
                print(f"⚠️ 메타데이터 모델 파일 없음: {metadata_path}")
                return False
            
            # 판매량 예측 모델들 로드
            sales_xgb_path = self.get_actual_file_path(
                "predict_product_model_sales_xgb.json", str(predict_path)
            )
            sales_rf_path = self.get_actual_file_path(
                "predict_product_model_sales_rf.pkl", str(predict_path)
            )
            
            if os.path.exists(sales_xgb_path) and os.path.exists(sales_rf_path):
                # XGBoost 모델 로드
                xgb_model = xgb.XGBRegressor()
                xgb_model.load_model(sales_xgb_path)
                
                # RandomForest 모델 로드
                with open(sales_rf_path, 'rb') as f:
                    rf_model = pickle.load(f)
                
                self._sales_predictor = {'xgb': xgb_model, 'rf': rf_model}
                print("✅ 판매량 예측 모델 로드 완료")
            else:
                print(f"⚠️ 판매량 모델 파일 없음: {sales_xgb_path}, {sales_rf_path}")
                return False
            
            # 인코더들 로드
            encoders_path = self.get_actual_file_path(
                "predict_product_model_encoders.pkl", str(predict_path)
            )
            if os.path.exists(encoders_path):
                with open(encoders_path, 'rb') as f:
                    self._encoders = pickle.load(f)
                print("✅ 인코더들 로드 완료")
            else:
                print(f"⚠️ 인코더 파일 없음: {encoders_path}")
                return False
            
            # 데이터 로드
            self._load_data(str(data_path))
            
            self._model = True  # 모델 로드 완료 표시
            print("✅ PredictProductModel 로드 완료")
            return True
            
        except Exception as e:
            print(f"❌ 모델 로드 실패: {e}")
            return False
    
    def _load_data(self, data_path: str):
        """필요한 데이터 로드"""
        try:
            import pandas as pd
            
            # CLIP 임베딩 로드
            clip_path = os.path.join(data_path, "caption(fashion-clip)_embedding.csv")
            if os.path.exists(clip_path):
                self._clip_embeddings = pd.read_csv(clip_path)
                print("✅ CLIP 임베딩 로드 완료")
            
            # 이미지 임베딩 로드
            img_path = os.path.join(data_path, "image_embedding.csv")
            if os.path.exists(img_path):
                self._image_embeddings = pd.read_csv(img_path)
                print("✅ 이미지 임베딩 로드 완료")
            
            # 감정분석 데이터 로드
            sentiment_path = os.path.join(data_path, "reviews_with_ai_sentiment_analysis.csv")
            if os.path.exists(sentiment_path):
                sentiment_df = pd.read_csv(sentiment_path)
                # product_id별 감정 점수 집계
                sentiment_cols = [
                    '전체긍정확률', '착용감_긍정확률', '디자인_긍정확률', '가격_긍정확률',
                    '품질_긍정확률', '크기_긍정확률', '소재_긍정확률', '배송_긍정확률',
                    '색상_긍정확률', '스타일_긍정확률', '사이즈_긍정확률', '핏_긍정확률',
                    '편안함_긍정확률', '내구성_긍정확률'
                ]
                self._sentiment_data = sentiment_df.groupby('product_id')[sentiment_cols].mean().reset_index()
                print("✅ 감정분석 데이터 로드 완료")
                
        except Exception as e:
            print(f"⚠️ 데이터 로드 실패: {e}")
    
    def is_loaded(self) -> bool:
        """모델이 로드되었는지 확인"""
        return self._model is not None
    
    def get_model_info(self) -> Dict[str, Any]:
        """모델 정보 반환"""
        return {
            "model_loaded": self.is_loaded(),
            "metadata_predictor_loaded": self._metadata_predictor is not None,
            "sales_predictor_loaded": self._sales_predictor is not None,
            "encoders_loaded": self._encoders is not None,
            "clip_embeddings_loaded": self._clip_embeddings is not None,
            "image_embeddings_loaded": self._image_embeddings is not None,
            "sentiment_data_loaded": self._sentiment_data is not None
        }
