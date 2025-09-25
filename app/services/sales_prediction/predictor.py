"""
Predict Product Service - 실제 예측 로직
기존 기능과 충돌하지 않도록 독립적으로 구성
"""

import os
import tempfile
import numpy as np
import pandas as pd
from PIL import Image
from typing import Dict, Any, Optional
from .model import PredictProductModel

class PredictionService:
    """제품 예측 서비스"""
    
    def __init__(self):
        self.model_service = PredictProductModel()
        
        # 제품 정보 매핑을 위한 데이터 로드
        self._load_product_mapping()
    
    def _load_product_mapping(self):
        """제품 정보 매핑 데이터 로드"""
        try:
            import pandas as pd
            import os
            
            # product.csv 로드
            product_path = os.path.join(self.model_service.data_path, "product.csv")
            if os.path.exists(product_path):
                self.product_df = pd.read_csv(product_path)
                print(f"✅ 제품 정보 로드 완료: {len(self.product_df)}개 제품")
            else:
                print("⚠️ product.csv 파일을 찾을 수 없습니다.")
                self.product_df = None
                
        except Exception as e:
            print(f"⚠️ 제품 정보 로드 실패: {e}")
            self.product_df = None
    
    def _get_product_info_by_image(self, image_filename: str) -> Dict[str, Any]:
        """이미지 파일명으로 제품 정보 조회"""
        if self.product_df is None:
            return None
            
        try:
            # 이미지 파일명에서 product_id 추출 (문자열로 유지)
            product_id = image_filename.split('_')[0]
            
            # 제품 정보 찾기 (문자열로 검색)
            product_info = self.product_df[self.product_df['product_id'] == product_id]
            if not product_info.empty:
                info = product_info.iloc[0]
                return {
                    'brand': info['brand'],
                    'category': info['category_l1'],
                    'gender': info['gender'],
                    'price': info['price'],
                    'views': info['views_1m'],
                    'hearts': info['hearts'],
                    'reviews': info['reviews_count'],
                    'rating': info['rating_avg']
                }
        except Exception as e:
            print(f"제품 정보 조회 실패: {e}")
        
        return None
    
    def _encode_categorical_features(self, brand: str, category: str, gender: str) -> Dict[str, int]:
        """카테고리 특성을 숫자로 인코딩"""
        try:
            # 브랜드 인코딩
            if hasattr(self.model_service, 'brand_encoder') and self.model_service.brand_encoder is not None:
                try:
                    brand_encoded = self.model_service.brand_encoder.transform([brand])[0]
                except ValueError:
                    # 알 수 없는 브랜드인 경우 0으로 설정
                    brand_encoded = 0
            else:
                brand_encoded = 0
            
            # 카테고리 인코딩
            if hasattr(self.model_service, 'category_encoder') and self.model_service.category_encoder is not None:
                try:
                    category_encoded = self.model_service.category_encoder.transform([category])[0]
                except ValueError:
                    # 알 수 없는 카테고리인 경우 0으로 설정
                    category_encoded = 0
            else:
                category_encoded = 0
            
            # 성별 인코딩
            if hasattr(self.model_service, 'gender_encoder') and self.model_service.gender_encoder is not None:
                try:
                    gender_encoded = self.model_service.gender_encoder.transform([gender])[0]
                except ValueError:
                    # 알 수 없는 성별인 경우 0으로 설정
                    gender_encoded = 0
            else:
                gender_encoded = 0
            
            return {
                'brand': brand_encoded,
                'category': category_encoded,
                'gender': gender_encoded
            }
            
        except Exception as e:
            print(f"카테고리 인코딩 실패: {e}")
            return {'brand': 0, 'category': 0, 'gender': 0}
    
    def predict_from_image(self, image_path: str) -> Dict[str, Any]:
        """이미지로부터 제품 예측"""
        try:
            # 모델이 로드되지 않았으면 로드 시도
            if not self.model_service.is_loaded():
                if not self.model_service.load_model():
                    raise ValueError("모델 로드에 실패했습니다.")
            
            # 이미지 파일명 추출
            import os
            image_filename = os.path.basename(image_path)
            
            # 실제 제품 정보 조회 (우선순위 1)
            actual_product_info = self._get_product_info_by_image(image_filename)
            
            if actual_product_info:
                # 실제 제품 정보가 있으면 사용
                print(f"✅ 실제 제품 정보 사용: {image_filename}")
                metadata = {
                    'price': actual_product_info['price'],
                    'views': actual_product_info['views'],
                    'hearts': actual_product_info['hearts'],
                    'reviews': actual_product_info['reviews'],
                    'rating': actual_product_info['rating'],
                    'brand': actual_product_info['brand'],
                    'category': actual_product_info['category'],
                    'gender': actual_product_info['gender']
                }
                
                # 카테고리 특성을 숫자로 인코딩
                encoded_features = self._encode_categorical_features(
                    metadata['brand'], metadata['category'], metadata['gender']
                )
                metadata.update(encoded_features)
                
            else:
                # 실제 제품 정보가 없으면 예측 사용
                print(f"⚠️ 실제 제품 정보 없음, 예측 사용: {image_filename}")
                
                # 이미지 특성 추출
                image_features = self._extract_image_features(image_path)
                if image_features is None:
                    raise ValueError("이미지 특성 추출에 실패했습니다.")
                
                # 메타데이터 예측
                metadata = self._predict_metadata(image_features)
                
                # 카테고리 특성을 숫자로 인코딩
                encoded_features = self._encode_categorical_features(
                    metadata['brand'], metadata['category'], metadata['gender']
                )
                metadata.update(encoded_features)
            
            # 판매량 예측 (이미지 특성 필요)
            if actual_product_info:
                # 실제 제품 정보 사용 시에도 이미지 특성 추출 필요
                image_features = self._extract_image_features(image_path)
                if image_features is None:
                    raise ValueError("이미지 특성 추출에 실패했습니다.")
            
            sales_prediction = self._predict_sales(image_features, metadata)
            
            # 감정분석 예측
            sentiment_analysis = self._predict_sentiment(image_features)
            
            # 상세 분석 생성
            detailed_analysis = self._generate_detailed_analysis(metadata, sales_prediction, sentiment_analysis)
            
            return {
                'predicted_sales': sales_prediction['sales'],
                'estimated_price': int(metadata['price']),
                'estimated_views_1m': int(metadata['views']),
                'estimated_hearts': int(metadata['hearts']),
                'estimated_reviews_count': int(metadata['reviews']),
                'estimated_rating': round(metadata['rating'], 1),
                'estimated_brand': metadata['brand'] if isinstance(metadata['brand'], str) else "Unknown",
                'estimated_category': metadata['category'] if isinstance(metadata['category'], str) else "Unknown",
                'estimated_gender': metadata['gender'] if isinstance(metadata['gender'], str) else "UNISEX",
                'sentiment_analysis': sentiment_analysis,
                'detailed_analysis': detailed_analysis
            }
            
        except Exception as e:
            print(f"예측 실패: {e}")
            raise
    
    def _extract_image_features(self, image_path: str) -> Optional[np.ndarray]:
        """이미지 특성 추출"""
        try:
            # 이미지 로드
            image = Image.open(image_path).convert("RGB")
            
            # CLIP 임베딩 유사도 검색 (우선순위 1)
            if self.model_service._clip_embeddings is not None:
                clip_features = self._find_similar_clip_embedding(image)
                if clip_features is not None:
                    return clip_features
            
            # 이미지 임베딩 유사도 검색 (우선순위 2)
            if self.model_service._image_embeddings is not None:
                img_features = self._find_similar_image_embedding(image)
                if img_features is not None:
                    return img_features
            
            # 기본 특성 반환 (폴백)
            return np.zeros(512)
            
        except Exception as e:
            print(f"이미지 특성 추출 실패: {e}")
            return None
    
    def _find_similar_clip_embedding(self, image: Image.Image) -> Optional[np.ndarray]:
        """CLIP 임베딩 유사도 검색"""
        try:
            from transformers import CLIPProcessor, CLIPModel
            import torch
            from sklearn.metrics.pairwise import cosine_similarity
            
            # 1. 새로운 이미지의 CLIP 임베딩 생성
            model_name = "openai/clip-vit-base-patch32"
            clip_model = CLIPModel.from_pretrained(model_name)
            clip_processor = CLIPProcessor.from_pretrained(model_name)
            
            inputs = clip_processor(images=image, return_tensors="pt")
            
            with torch.no_grad():
                new_embedding = clip_model.get_image_features(**inputs)
                new_embedding = new_embedding / new_embedding.norm(dim=-1, keepdim=True)
                new_embedding = new_embedding.cpu().numpy().flatten()
            
            # 2. 기존 CLIP 임베딩들과 유사도 계산
            clip_data = self.model_service._clip_embeddings
            if clip_data is None or len(clip_data) == 0:
                return new_embedding
            
            # CLIP 임베딩 차원 컬럼들
            dim_cols = [f'dim_{i}' for i in range(1, 513)]
            available_dims = [col for col in dim_cols if col in clip_data.columns]
            
            if len(available_dims) < 512:
                return new_embedding
            
            # 기존 CLIP 임베딩들
            existing_embeddings = clip_data[available_dims[:512]].values
            
            # 3. 코사인 유사도 계산
            similarities = cosine_similarity(
                new_embedding.reshape(1, -1),
                existing_embeddings
            )[0]
            
            # 4. 상위 k개 선택 (top_k=5)
            top_k = 5
            top_indices = similarities.argsort()[-top_k:][::-1]
            top_similarities = similarities[top_indices]
            
            # 5. 가중 평균 (유사도가 높을수록 더 큰 가중치)
            weights = top_similarities / top_similarities.sum()
            similar_embeddings = existing_embeddings[top_indices]
            weighted_embedding = np.average(similar_embeddings, axis=0, weights=weights)
            
            print(f"✅ CLIP 유사도 검색 완료 (상위 {top_k}개 평균, 유사도: {top_similarities[0]:.3f})")
            return weighted_embedding
            
        except Exception as e:
            print(f"CLIP 유사도 검색 실패: {e}")
            return None
    
    def _find_similar_image_embedding(self, image: Image.Image) -> Optional[np.ndarray]:
        """이미지 임베딩 유사도 검색"""
        try:
            import torch
            from torchvision import models, transforms
            from sklearn.metrics.pairwise import cosine_similarity
            
            # 1. 새로운 이미지의 ResNet 특성 추출
            resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            resnet.fc = torch.nn.Identity()  # 2048차원 특성벡터
            resnet.eval()
            
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            
            image_tensor = transform(image).unsqueeze(0)
            
            with torch.no_grad():
                new_features = resnet(image_tensor).cpu().numpy().flatten()
            
            # 512차원으로 맞추기
            if len(new_features) > 512:
                new_features = new_features[:512]
            elif len(new_features) < 512:
                padding = np.zeros(512 - len(new_features))
                new_features = np.concatenate([new_features, padding])
            
            # 2. 기존 이미지 임베딩들과 유사도 계산
            img_data = self.model_service._image_embeddings
            if img_data is None or len(img_data) == 0:
                return new_features
            
            # 이미지 임베딩 차원 컬럼들
            feature_cols = [str(i) for i in range(1, 513)]
            available_features = [col for col in feature_cols if col in img_data.columns]
            
            if len(available_features) < 512:
                return new_features
            
            # 기존 이미지 임베딩들
            existing_embeddings = img_data[available_features[:512]].values
            
            # 3. 코사인 유사도 계산
            similarities = cosine_similarity(
                new_features.reshape(1, -1),
                existing_embeddings
            )[0]
            
            # 4. 상위 k개 선택 (top_k=5)
            top_k = 5
            top_indices = similarities.argsort()[-top_k:][::-1]
            top_similarities = similarities[top_indices]
            
            # 5. 가중 평균
            weights = top_similarities / top_similarities.sum()
            similar_embeddings = existing_embeddings[top_indices]
            weighted_embedding = np.average(similar_embeddings, axis=0, weights=weights)
            
            print(f"✅ 이미지 임베딩 유사도 검색 완료 (상위 {top_k}개 평균, 유사도: {top_similarities[0]:.3f})")
            return weighted_embedding
            
        except Exception as e:
            print(f"이미지 임베딩 유사도 검색 실패: {e}")
            return None
    
    def _predict_metadata(self, image_features: np.ndarray) -> Dict[str, Any]:
        """메타데이터 예측"""
        try:
            features = image_features.reshape(1, -1)
            predictor = self.model_service._metadata_predictor
            encoders = self.model_service._encoders
            
            # 기본 메타데이터 예측
            pred_price = predictor['price'].predict(features)[0]
            pred_views = max(0, int(predictor['views'].predict(features)[0]))
            pred_hearts = max(0, int(predictor['hearts'].predict(features)[0]))
            pred_reviews = max(0, int(predictor['reviews'].predict(features)[0]))
            pred_rating = max(1.0, min(5.0, predictor['rating'].predict(features)[0]))
            
            # 인코딩된 값들을 원래 값으로 변환
            try:
                pred_brand_idx = int(predictor['brand'].predict(features)[0])
                pred_brand = encoders['brand_encoder'].inverse_transform([pred_brand_idx])[0]
            except:
                pred_brand = "Unknown"
            
            try:
                pred_category_idx = int(predictor['category'].predict(features)[0])
                pred_category = encoders['category_encoder'].inverse_transform([pred_category_idx])[0]
            except:
                pred_category = "Unknown"
            
            try:
                pred_gender_idx = int(predictor['gender'].predict(features)[0])
                pred_gender = encoders['gender_encoder'].inverse_transform([pred_gender_idx])[0]
            except:
                pred_gender = "UNISEX"
            
            return {
                'price': int(pred_price),
                'views': pred_views,
                'hearts': pred_hearts,
                'reviews': pred_reviews,
                'rating': round(pred_rating, 1),
                'brand': pred_brand,
                'category': pred_category,
                'gender': pred_gender
            }
            
        except Exception as e:
            print(f"메타데이터 예측 실패: {e}")
            # 기본값 반환
            return {
                'price': 50000,
                'views': 100,
                'hearts': 10,
                'reviews': 5,
                'rating': 4.0,
                'brand': "Unknown",
                'category': "Unknown",
                'gender': "UNISEX"
            }
    
    def _predict_sales(self, image_features: np.ndarray, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """판매량 예측"""
        try:
            # 특성 결합 (8개 메타데이터만 사용 - 학습 시와 동일)
            # 브랜드, 카테고리, 성별은 이미 숫자로 인코딩되어 있음
            metadata_vector = np.array([[
                metadata['price'], metadata['views'], metadata['hearts'],
                metadata['reviews'], metadata['rating'], metadata['brand'],
                metadata['category'], metadata['gender']
            ]], dtype=np.float32)  # float32로 명시적 변환
            
            combined_features = np.hstack([image_features.reshape(1, -1), metadata_vector])
            
            # 앙상블 예측
            sales_pred_xgb = self.model_service._sales_predictor['xgb'].predict(combined_features)[0]
            sales_pred_rf = self.model_service._sales_predictor['rf'].predict(combined_features)[0]
            sales_pred_ensemble = 0.7 * sales_pred_xgb + 0.3 * sales_pred_rf
            
            # 로그 변환 되돌리기
            final_sales = int(np.expm1(sales_pred_ensemble))
            
            return {'sales': final_sales}
            
        except Exception as e:
            print(f"판매량 예측 실패: {e}")
            return {'sales': 1000}  # 기본값
    
    def _predict_sentiment(self, image_features: np.ndarray) -> Dict[str, float]:
        """감정분석 예측"""
        try:
            features = image_features.reshape(1, -1)
            predictor = self.model_service._metadata_predictor
            
            sentiment_cols = [
                '전체긍정확률', '착용감_긍정확률', '디자인_긍정확률', '가격_긍정확률',
                '품질_긍정확률', '크기_긍정확률', '소재_긍정확률', '배송_긍정확률',
                '색상_긍정확률', '스타일_긍정확률', '사이즈_긍정확률', '핏_긍정확률',
                '편안함_긍정확률', '내구성_긍정확률'
            ]
            
            sentiment_predictions = {}
            for col in sentiment_cols:
                if col in predictor:
                    pred_value = predictor[col].predict(features)[0]
                    sentiment_predictions[col] = max(0.0, min(1.0, pred_value))
            
            return sentiment_predictions
            
        except Exception as e:
            print(f"감정분석 예측 실패: {e}")
            # 기본값 반환
            return {col: 0.5 for col in [
                '전체긍정확률', '착용감_긍정확률', '디자인_긍정확률', '가격_긍정확률',
                '품질_긍정확률', '크기_긍정확률', '소재_긍정확률', '배송_긍정확률',
                '색상_긍정확률', '스타일_긍정확률', '사이즈_긍정확률', '핏_긍정확률',
                '편안함_긍정확률', '내구성_긍정확률'
            ]}
    
    def _decode_gender(self, gender_encoded: int) -> str:
        """인코딩된 성별을 원래 문자열로 디코딩"""
        try:
            if hasattr(self.model_service, 'gender_encoder') and self.model_service.gender_encoder is not None:
                return self.model_service.gender_encoder.inverse_transform([gender_encoded])[0]
            else:
                return "UNISEX"
        except:
            return "UNISEX"
    
    def _decode_category(self, category_encoded: int) -> str:
        """인코딩된 카테고리를 원래 문자열로 디코딩"""
        try:
            if hasattr(self.model_service, 'category_encoder') and self.model_service.category_encoder is not None:
                print(f"카테고리 디코딩 시도: {category_encoded}")
                result = self.model_service.category_encoder.inverse_transform([category_encoded])[0]
                print(f"카테고리 디코딩 결과: {result}")
                return result
            else:
                print("카테고리 인코더가 없습니다.")
                return "Unknown"
        except Exception as e:
            print(f"카테고리 디코딩 실패: {e}")
            return "Unknown"

    def _generate_detailed_analysis(self, metadata: Dict[str, Any], sales_prediction: Dict[str, Any], sentiment_analysis: Dict[str, float]) -> Dict[str, Any]:
        """상세 분석 생성"""
        try:
            price = metadata['price']
            views = metadata['views']
            hearts = metadata['hearts']
            reviews = metadata['reviews']
            rating = metadata['rating']
            sales = sales_prediction['sales']
            
            # 가격대 분석
            if price >= 100000:
                price_segment = "프리미엄"
                price_desc = "고가 제품"
            elif price >= 50000:
                price_segment = "중고가"
                price_desc = "일반적인 가격대"
            else:
                price_segment = "저가"
                price_desc = "합리적인 가격대"
            
            # 인기도 분석
            popularity_score = min(100, (hearts/100 + views/1000 + reviews/50))
            if popularity_score >= 80:
                popularity_level = "매우 높음"
            elif popularity_score >= 60:
                popularity_level = "높음"
            elif popularity_score >= 40:
                popularity_level = "보통"
            else:
                popularity_level = "낮음"
            
            # 품질 분석
            if rating >= 4.5:
                quality_level = "최고급"
            elif rating >= 4.0:
                quality_level = "고품질"
            elif rating >= 3.5:
                quality_level = "양호"
            else:
                quality_level = "개선 필요"
            
            # 시장 예측
            if sales >= 5000:
                market_potential = "베스트셀러"
            elif sales >= 2000:
                market_potential = "인기 상품"
            elif sales >= 500:
                market_potential = "일반적 판매"
            else:
                market_potential = "틈새 상품"
            
            # 감정분석 기반 상세 분석
            strength_areas = []
            improvement_areas = []
            
            for aspect, prob in sentiment_analysis.items():
                aspect_name = aspect.replace('_긍정확률', '')
                if prob >= 0.65:  # 65% 이상을 강점으로
                    strength_areas.append(aspect_name)
                # 개선 영역은 표시하지 않음
            
            return {
                'price_analysis': {
                    'segment': price_segment,
                    'description': price_desc,
                    'competitiveness': '높음' if price < 50000 else '보통'
                },
                'popularity_analysis': {
                    'score': round(popularity_score, 1),
                    'level': popularity_level,
                    'social_proof': '강함' if hearts > 100 else '보통'
                },
                'quality_analysis': {
                    'rating_level': quality_level,
                    'reliability': '높음' if reviews > 50 else '보통',
                    'expected_satisfaction': '높음' if rating > 4.0 else '보통'
                },
                'market_analysis': {
                    'potential': market_potential,
                    'target_audience': f"{self._decode_gender(metadata['gender'])} 타겟",
                    'category_performance': f"{self._decode_category(metadata['category'])} 카테고리"
                },
                'sentiment_analysis': {
                    'customer_satisfaction': {
                        '착용감': '만족' if sentiment_analysis.get('착용감_긍정확률', 0.5) >= 0.65 else ('불만족' if sentiment_analysis.get('착용감_긍정확률', 0.5) < 0.5 else '보통'),
                        '디자인': '만족' if sentiment_analysis.get('디자인_긍정확률', 0.5) >= 0.65 else ('불만족' if sentiment_analysis.get('디자인_긍정확률', 0.5) < 0.5 else '보통'),
                        '품질': '만족' if sentiment_analysis.get('품질_긍정확률', 0.5) >= 0.65 else ('불만족' if sentiment_analysis.get('품질_긍정확률', 0.5) < 0.5 else '보통'),
                        '가격': '만족' if sentiment_analysis.get('가격_긍정확률', 0.5) >= 0.65 else ('불만족' if sentiment_analysis.get('가격_긍정확률', 0.5) < 0.5 else '보통'),
                        '스타일': '만족' if sentiment_analysis.get('스타일_긍정확률', 0.5) >= 0.65 else ('불만족' if sentiment_analysis.get('스타일_긍정확률', 0.5) < 0.5 else '보통')
                    },
                    'strength_areas': strength_areas,
                    'improvement_areas': improvement_areas
                },
                'recommendation': {
                    'launch_decision': '추천' if sales > 1000 else '신중 검토',
                    'marketing_focus': '품질 강조' if rating > 4.0 else '가격 경쟁력',
                    'risk_level': '낮음' if sales > 1500 else '보통',
                    'key_selling_points': strength_areas,
                    'improvement_needed': []  # 개선 영역은 표시하지 않음
                }
            }
            
        except Exception as e:
            print(f"상세 분석 생성 실패: {e}")
            return {
                'price_analysis': {'segment': '중고가', 'description': '일반적인 가격대', 'competitiveness': '보통'},
                'popularity_analysis': {'score': 50.0, 'level': '보통', 'social_proof': '보통'},
                'quality_analysis': {'rating_level': '양호', 'reliability': '보통', 'expected_satisfaction': '보통'},
                'market_analysis': {'potential': '일반적 판매', 'target_audience': 'UNISEX 타겟', 'category_performance': 'Unknown 카테고리'},
                'sentiment_analysis': {'customer_satisfaction': {}, 'strength_areas': [], 'improvement_areas': []},
                'recommendation': {'launch_decision': '신중 검토', 'marketing_focus': '가격 경쟁력', 'risk_level': '보통', 'key_selling_points': [], 'improvement_needed': []}
            }
