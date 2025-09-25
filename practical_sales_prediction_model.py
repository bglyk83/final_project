#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Practical Sales Prediction Model - 실무용 판매량 예측 모델
이미지만으로 판매량 및 모든 관련 지표를 예측하는 실무 중심 모델

Requirements:
- numpy>=1.26.4
- pandas
- scikit-learn
- torch
- torchvision
- transformers
- pillow
- xgboost
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics.pairwise import cosine_similarity
import xgboost as xgb
import pickle
import warnings
warnings.filterwarnings('ignore')


class PracticalSalesPredictionModel:
    """실무용 판매량 예측 모델 - 이미지 중심"""
    
    def __init__(self, data_path=".", img_dir="./only_product_images"):
        self.data_path = data_path
        self.img_dir = img_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # 모델 초기화
        self.image_model = None
        self.clip_model = None
        self.metadata_predictor = None
        self.sales_predictor = None
        self.scaler = StandardScaler()
        
        # 인코더들
        self.brand_encoder = LabelEncoder()
        self.category_encoder = LabelEncoder()
        self.gender_encoder = LabelEncoder()
        
        # 데이터
        self.data = None
        self.clip_embeddings = None
        self.image_embeddings = None
        self.sentiment_data = None
        
    def load_data(self):
        """강화된 데이터 로드 (CLIP + 감정분석 포함)"""
        print("📁 강화된 실무용 데이터 로딩 중...")
        
        # 기본 CSV 파일 로드
        product_df = pd.read_csv(os.path.join(self.data_path, "product.csv"))
        image_df = pd.read_csv(os.path.join(self.data_path, "only_product.csv"))
        caption_df = pd.read_csv(os.path.join(self.data_path, "only_product_caption.csv"))
        
        # CLIP 임베딩 로드
        try:
            clip_df = pd.read_csv(os.path.join(self.data_path, "caption(fashion-clip)_embedding.csv"))
            print(f"✅ CLIP 임베딩 로드: {clip_df.shape}")
            self.clip_embeddings = clip_df
        except:
            print("⚠️ CLIP 임베딩 파일 없음")
            self.clip_embeddings = None
        
        # 이미지 임베딩 로드 (미리 계산된 것)
        try:
            img_emb_df = pd.read_csv(os.path.join(self.data_path, "image_embedding.csv"))
            print(f"✅ 이미지 임베딩 로드: {img_emb_df.shape}")
            self.image_embeddings = img_emb_df
        except:
            print("⚠️ 이미지 임베딩 파일 없음")
            self.image_embeddings = None
        
        # 감정 분석 데이터 로드
        try:
            sentiment_df = pd.read_csv(os.path.join(self.data_path, "reviews_with_ai_sentiment_analysis.csv"))
            print(f"✅ 감정 분석 데이터 로드: {sentiment_df.shape}")
            
            # product_id별 감정 점수 집계
            sentiment_cols = [
                '전체긍정확률', '착용감_긍정확률', '디자인_긍정확률', '가격_긍정확률',
                '품질_긍정확률', '크기_긍정확률', '소재_긍정확률', '배송_긍정확률',
                '색상_긍정확률', '스타일_긍정확률', '사이즈_긍정확률', '핏_긍정확률',
                '편안함_긍정확률', '내구성_긍정확률'
            ]
            
            sentiment_agg = sentiment_df.groupby('product_id')[sentiment_cols].mean().reset_index()
            self.sentiment_data = sentiment_agg
            print(f"✅ 감정 분석 집계 완료: {sentiment_agg.shape}")
        except Exception as e:
            print(f"⚠️ 감정 분석 데이터 로드 실패: {e}")
            self.sentiment_data = None
        
        # caption_df에서 product_id 추출
        caption_df['product_id'] = caption_df['image_file'].str.split('_').str[0]
        
        # product_id 타입 통일 (문자열로)
        product_df['product_id'] = product_df['product_id'].astype(str)
        caption_df['product_id'] = caption_df['product_id'].astype(str)
        
        # 데이터 병합 (caption 기준으로)
        print(f"product_df 크기: {product_df.shape}")
        print(f"caption_df 크기: {caption_df.shape}")
        
        # caption과 product 병합 (caption이 실제 이미지 파일 기준)
        merged = pd.merge(caption_df, product_df, on="product_id", how="inner")
        print(f"병합 후: {merged.shape}")
        
        if len(merged) == 0:
            print("❌ 데이터 병합 결과가 비어있습니다!")
            print("product_id 매칭 확인:")
            print(f"product_df product_id 샘플: {product_df['product_id'].head().tolist()}")
            print(f"caption_df product_id 샘플: {caption_df['product_id'].head().tolist()}")
            raise ValueError("데이터 병합 실패 - product_id 매칭 문제")
        
        # 감정 분석 데이터 병합
        if self.sentiment_data is not None:
            self.sentiment_data['product_id'] = self.sentiment_data['product_id'].astype(str)
            merged = pd.merge(merged, self.sentiment_data, on="product_id", how="left")
            print("✅ 감정 분석 데이터 병합 완료")
        
        # 결측값 처리
        merged = merged.fillna({
            'brand': 'Unknown',
            'category_l1': 'Unknown',
            'gender': 'UNISEX',
            'price': merged['price'].median(),
            'rating_avg': 4.0,
            'reviews_count': 0,
            'hearts': 0,
            'views_1m': 0
        })
        
        # 감정 분석 결측값 처리
        if self.sentiment_data is not None:
            sentiment_cols = [col for col in merged.columns if col.endswith('_긍정확률')]
            for col in sentiment_cols:
                merged[col] = merged[col].fillna(0.5)  # 중립값
        
        self.data = merged
        print(f"✅ 강화된 데이터 로드 완료: {self.data.shape}")
        
        return self.data
    
    def setup_image_model(self):
        """이미지 특성 추출 모델 설정"""
        print("🔧 이미지 모델 설정 중...")
        
        # 이미지 전처리
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        
        # ResNet50 모델 로드
        try:
            self.image_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self.image_model.fc = torch.nn.Identity()  # 2048차원 특성벡터
            self.image_model = self.image_model.to(self.device).eval()
            print("✅ ResNet50 모델 준비 완료 (2048차원)")
        except:
            # 폴백: ResNet18
            print("WARNING: ResNet50 실패. ResNet18 사용...")
            self.image_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self.image_model.fc = torch.nn.Identity()  # 512차원 특성벡터
            self.image_model = self.image_model.to(self.device).eval()
            print("✅ ResNet18 모델 준비 완료 (512차원)")
    
    def setup_clip_model(self):
        """CLIP 모델 설정 (유사도 검색용)"""
        print("🔧 CLIP 모델 설정 중...")
        
        try:
            from transformers import CLIPProcessor, CLIPModel
            
            # CLIP 모델 로드
            model_name = "openai/clip-vit-base-patch32"
            self.clip_model = CLIPModel.from_pretrained(model_name)
            self.clip_processor = CLIPProcessor.from_pretrained(model_name)
            self.clip_model = self.clip_model.to(self.device).eval()
            print("✅ CLIP 모델 준비 완료")
        except Exception as e:
            print(f"⚠️ CLIP 모델 로드 실패: {e}")
            self.clip_model = None
            self.clip_processor = None
    
    def generate_clip_embedding(self, image_path):
        """새로운 이미지의 CLIP 임베딩 생성"""
        if self.clip_model is None or self.clip_processor is None:
            return None
        
        try:
            # 이미지 로드
            image = Image.open(image_path).convert("RGB")
            
            # CLIP 전처리
            inputs = self.clip_processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # CLIP 임베딩 생성
            with torch.no_grad():
                image_features = self.clip_model.get_image_features(**inputs)
                # 정규화
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
            return image_features.cpu().numpy().flatten()
            
        except Exception as e:
            print(f"⚠️ CLIP 임베딩 생성 실패 {image_path}: {e}")
            return None
    
    def find_similar_clip_embedding(self, new_embedding, top_k=5):
        """CLIP 임베딩 유사도 검색"""
        if self.clip_embeddings is None or new_embedding is None:
            return None
        
        try:
            # CLIP 임베딩 차원 컬럼들
            dim_cols = [f'dim_{i}' for i in range(1, 513)]
            available_dims = [col for col in dim_cols if col in self.clip_embeddings.columns]
            
            if len(available_dims) < 500:
                return None
            
            # 기존 CLIP 임베딩들
            existing_embeddings = self.clip_embeddings[available_dims[:512]].values
            
            # 코사인 유사도 계산
            similarities = cosine_similarity(
                new_embedding.reshape(1, -1),
                existing_embeddings
            )[0]
            
            # 상위 k개 선택
            top_indices = similarities.argsort()[-top_k:][::-1]
            top_similarities = similarities[top_indices]
            
            # 가중 평균 (유사도가 높을수록 더 큰 가중치)
            weights = top_similarities / top_similarities.sum()
            similar_embeddings = existing_embeddings[top_indices]
            weighted_embedding = np.average(similar_embeddings, axis=0, weights=weights)
            
            print(f"✅ CLIP 유사도 검색 완료 (상위 {top_k}개 평균, 유사도: {top_similarities[0]:.3f})")
            return weighted_embedding
            
        except Exception as e:
            print(f"⚠️ CLIP 유사도 검색 실패: {e}")
            return None
    
    def find_similar_image_embedding(self, new_embedding, top_k=5):
        """이미지 임베딩 유사도 검색"""
        if self.image_embeddings is None or new_embedding is None:
            return None
        
        try:
            # 이미지 임베딩 차원 컬럼들
            feature_cols = [str(i) for i in range(1, 513)]
            available_features = [col for col in feature_cols if col in self.image_embeddings.columns]
            
            if len(available_features) < 500:
                return None
            
            # 기존 이미지 임베딩들
            existing_embeddings = self.image_embeddings[available_features[:512]].values
            
            # 코사인 유사도 계산
            similarities = cosine_similarity(
                new_embedding.reshape(1, -1),
                existing_embeddings
            )[0]
            
            # 상위 k개 선택
            top_indices = similarities.argsort()[-top_k:][::-1]
            top_similarities = similarities[top_indices]
            
            # 가중 평균
            weights = top_similarities / top_similarities.sum()
            similar_embeddings = existing_embeddings[top_indices]
            weighted_embedding = np.average(similar_embeddings, axis=0, weights=weights)
            
            print(f"✅ 이미지 임베딩 유사도 검색 완료 (상위 {top_k}개 평균, 유사도: {top_similarities[0]:.3f})")
            return weighted_embedding
            
        except Exception as e:
            print(f"⚠️ 이미지 임베딩 유사도 검색 실패: {e}")
            return None
    
    def extract_single_image_features(self, image_path):
        """단일 이미지에서 특성 추출 (유사도 검색 기반)"""
        
        # 1. 새로운 이미지의 CLIP 임베딩 생성
        new_clip_embedding = None
        if self.clip_model is not None:
            new_clip_embedding = self.generate_clip_embedding(image_path)
        
        # 2. CLIP 임베딩 유사도 검색
        if new_clip_embedding is not None and self.clip_embeddings is not None:
            similar_clip_embedding = self.find_similar_clip_embedding(new_clip_embedding)
            if similar_clip_embedding is not None:
                return similar_clip_embedding
        
        # 3. 이미지 임베딩 유사도 검색
        if new_clip_embedding is not None and self.image_embeddings is not None:
            similar_img_embedding = self.find_similar_image_embedding(new_clip_embedding)
            if similar_img_embedding is not None:
                return similar_img_embedding
        
        # 4. 실시간 ResNet 특성 추출 (폴백)
        if self.image_model is None:
            self.setup_image_model()
        
        try:
            # 이미지 경로 정리
            if not os.path.exists(image_path):
                # 확장자 추가 시도
                if not image_path.endswith('.jpg'):
                    image_path = f"{image_path}.jpg"
                
                # 경로 결합
                if not os.path.exists(image_path):
                    image_path = os.path.join(self.img_dir, os.path.basename(image_path))
            
            # 파일 존재 확인
            if not os.path.exists(image_path):
                print(f"⚠️ 이미지 파일 없음: {image_path}")
                return np.zeros(512)  # 더미 특성 반환
            
            image = Image.open(image_path).convert("RGB")
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # 특성 추출
            with torch.no_grad():
                features = self.image_model(image_tensor).cpu().numpy().flatten()
            
            # 512차원으로 맞추기
            if len(features) > 512:
                features = features[:512]
            elif len(features) < 512:
                padding = np.zeros(512 - len(features))
                features = np.concatenate([features, padding])
            
            print(f"✅ ResNet 특성 추출 완료: {len(features)}차원")
            return features
            
        except Exception as e:
            print(f"⚠️ 이미지 처리 실패 {image_path}: {e}")
            # 더미 특성 반환 (오류 시에도 계속 진행)
            return np.zeros(512)
    
    def create_training_data(self):
        """실무용 학습 데이터 생성"""
        print("🔄 실무용 학습 데이터 생성 중...")
        
        if self.data is None:
            self.load_data()
        
        print(f"전체 데이터 크기: {self.data.shape}")
        
        # 이미지 특성 추출
        image_features = []
        valid_indices = []
        
        # 전체 데이터로 확실한 학습
        print(f"전체 데이터로 학습: {self.data.shape}")
        
        for idx, row in self.data.iterrows():
            image_file = row['image_file']
            features = self.extract_single_image_features(image_file)
            
            # 유효한 특성인지 확인 (일부 0도 허용)
            if features is not None and len(features) > 0:
                # 전체가 0이 아니거나, CLIP/이미지 임베딩을 사용한 경우 유효
                zero_ratio = np.sum(features == 0) / len(features)
                if zero_ratio < 0.9:  # 90% 이상이 0이 아니면 유효
                    image_features.append(features)
                    valid_indices.append(idx)
                    
                    if len(image_features) % 100 == 0:
                        print(f"진행률: {len(image_features)}/{len(self.data)} (유효: {len(image_features)})")
        
        if len(image_features) == 0:
            raise ValueError("유효한 이미지 특성을 추출할 수 없습니다. 이미지 파일을 확인해주세요.")
        
        # 유효한 데이터만 선택
        valid_data = self.data.iloc[valid_indices].reset_index(drop=True)
        image_features = np.array(image_features)
        
        print(f"✅ 이미지 특성 추출 완료: {image_features.shape}")
        print(f"✅ 유효한 데이터: {valid_data.shape}")
        
        # 카테고리 인코딩
        valid_data['brand_encoded'] = self.brand_encoder.fit_transform(valid_data['brand'])
        valid_data['category_encoded'] = self.category_encoder.fit_transform(valid_data['category_l1'])
        valid_data['gender_encoded'] = self.gender_encoder.fit_transform(valid_data['gender'])
        
        # 카테고리 계층 분류를 위한 데이터 준비
        valid_data['main_category'] = valid_data['category_l1'].str.split('/').str[0]
        valid_data['sub_category'] = valid_data['category_l1'].str.split('/').str[1]
        
        # 메인/서브 카테고리 인코더
        self.main_category_encoder = LabelEncoder()
        self.sub_category_encoder = LabelEncoder()
        
        valid_data['main_category_encoded'] = self.main_category_encoder.fit_transform(valid_data['main_category'])
        valid_data['sub_category_encoded'] = self.sub_category_encoder.fit_transform(valid_data['sub_category'])
        
        return image_features, valid_data
    
    def train_metadata_predictor(self, image_features, data):
        """1단계: 이미지 → 메타데이터 + 감정분석 예측 모델 학습"""
        print("🤖 1단계: 메타데이터 + 감정분석 예측 모델 학습 중...")
        
        X = image_features  # 이미지 특성만 사용
        
        # 예측할 기본 메타데이터들
        y_price = data['price'].values
        y_views = data['views_1m'].values
        y_hearts = data['hearts'].values  
        y_reviews = data['reviews_count'].values
        y_rating = data['rating_avg'].values
        y_brand = data['brand_encoded'].values
        y_category = data['category_encoded'].values
        y_gender = data['gender_encoded'].values
        
        # 메타데이터 예측 모델들 (기존 구조 유지)
        self.metadata_predictor = {
            'price': RandomForestRegressor(n_estimators=100, random_state=42),
            'views': RandomForestRegressor(n_estimators=100, random_state=42),
            'hearts': RandomForestRegressor(n_estimators=100, random_state=42),
            'reviews': RandomForestRegressor(n_estimators=100, random_state=42),
            'rating': RandomForestRegressor(n_estimators=100, random_state=42),
            'brand': RandomForestRegressor(n_estimators=100, random_state=42),
            'category': RandomForestRegressor(n_estimators=200, random_state=42, max_depth=15),
            'gender': RandomForestRegressor(n_estimators=100, random_state=42)
        }
        
        # 카테고리 계층 분류 모델 추가
        self.category_hierarchy_predictor = {
            'main_category': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
            'sub_category': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        }
        
        # 감정분석 예측 모델들 추가
        if self.sentiment_data is not None:
            sentiment_cols = [
                '전체긍정확률', '착용감_긍정확률', '디자인_긍정확률', '가격_긍정확률',
                '품질_긍정확률', '크기_긍정확률', '소재_긍정확률', '배송_긍정확률',
                '색상_긍정확률', '스타일_긍정확률', '사이즈_긍정확률', '핏_긍정확률',
                '편안함_긍정확률', '내구성_긍정확률'
            ]
            
            for col in sentiment_cols:
                if col in data.columns:
                    self.metadata_predictor[col] = RandomForestRegressor(n_estimators=100, random_state=42)
            
            print(f"✅ 감정분석 예측 모델 {len(sentiment_cols)}개 추가")
        
        # 기본 메타데이터 학습
        print("가격 예측 모델 학습...")
        self.metadata_predictor['price'].fit(X, y_price)
        
        print("조회수 예측 모델 학습...")
        self.metadata_predictor['views'].fit(X, y_views)
        
        print("좋아요 예측 모델 학습...")
        self.metadata_predictor['hearts'].fit(X, y_hearts)
        
        print("리뷰수 예측 모델 학습...")
        self.metadata_predictor['reviews'].fit(X, y_reviews)
        
        print("평점 예측 모델 학습...")
        self.metadata_predictor['rating'].fit(X, y_rating)
        
        print("브랜드 예측 모델 학습...")
        self.metadata_predictor['brand'].fit(X, y_brand)
        
        print("카테고리 예측 모델 학습...")
        self.metadata_predictor['category'].fit(X, y_category)
        
        print("성별 예측 모델 학습...")
        self.metadata_predictor['gender'].fit(X, y_gender)
        
        # 카테고리 계층 분류 모델 학습
        print("메인 카테고리 예측 모델 학습...")
        y_main_category = data['main_category_encoded'].values
        self.category_hierarchy_predictor['main_category'].fit(X, y_main_category)
        
        print("서브 카테고리 예측 모델 학습...")
        y_sub_category = data['sub_category_encoded'].values
        self.category_hierarchy_predictor['sub_category'].fit(X, y_sub_category)
        
        # 감정분석 모델들 학습
        if self.sentiment_data is not None:
            for col in sentiment_cols:
                if col in data.columns and col in self.metadata_predictor:
                    print(f"{col} 예측 모델 학습...")
                    y_sentiment = data[col].values
                    self.metadata_predictor[col].fit(X, y_sentiment)
        
        print("✅ 전체 메타데이터 + 감정분석 예측 모델 학습 완료!")
        
        # 성능 평가
        eval_dict = {
            'price': y_price, 'views': y_views, 'hearts': y_hearts,
            'reviews': y_reviews, 'rating': y_rating
        }
        
        # 감정분석 성능도 평가
        if self.sentiment_data is not None:
            for col in sentiment_cols:
                if col in data.columns:
                    eval_dict[col] = data[col].values
        
        self.evaluate_metadata_predictors(X, eval_dict)
    
    def evaluate_metadata_predictors(self, X, y_dict):
        """메타데이터 예측 모델 성능 평가"""
        print("\n📊 메타데이터 예측 모델 성능:")
        
        X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)
        
        for name, y_values in y_dict.items():
            y_train, y_test = train_test_split(y_values, test_size=0.2, random_state=42)
            
            # 예측
            y_pred = self.metadata_predictor[name].predict(X_test)
            
            # 성능 계산
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            print(f"  {name}: MAE={mae:.2f}, R²={r2:.4f}")
    
    def train_sales_predictor(self, image_features, data):
        """2단계: 종합 판매량 예측 모델 학습"""
        print("🤖 2단계: 판매량 예측 모델 학습 중...")
        
        # 특성 결합: 이미지 + 예측된 메타데이터
        predicted_metadata = self.predict_metadata_batch(image_features)
        
        # 전체 특성 결합
        X_combined = np.hstack([
            image_features,  # 이미지 특성
            predicted_metadata  # 예측된 메타데이터
        ])
        
        # 판매량 (로그 변환)
        y_sales = np.log1p(data['sales_cum'].values)
        
        # 앙상블 모델 학습
        X_train, X_test, y_train, y_test = train_test_split(
            X_combined, y_sales, test_size=0.2, random_state=42
        )
        
        # XGBoost
        self.sales_predictor = {
            'xgb': xgb.XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=8,
                random_state=42,
                n_jobs=-1
            ),
            'rf': RandomForestRegressor(
                n_estimators=100,
                max_depth=12,
                random_state=42,
                n_jobs=-1
            )
        }
        
        print("XGBoost 학습 중...")
        self.sales_predictor['xgb'].fit(X_train, y_train)
        
        print("RandomForest 학습 중...")
        self.sales_predictor['rf'].fit(X_train, y_train)
        
        # 성능 평가
        y_pred_xgb = self.sales_predictor['xgb'].predict(X_test)
        y_pred_rf = self.sales_predictor['rf'].predict(X_test)
        y_pred_ensemble = 0.7 * y_pred_xgb + 0.3 * y_pred_rf
        
        # 로그 변환 되돌리기
        y_true = np.expm1(y_test)
        y_pred_final = np.expm1(y_pred_ensemble)
        
        mae = mean_absolute_error(y_true, y_pred_final)
        r2 = r2_score(y_true, y_pred_final)
        
        print(f"✅ 판매량 예측 모델 성능: MAE={mae:.2f}, R²={r2:.4f}")
        
        return {'mae': mae, 'r2': r2}
    
    def predict_metadata_batch(self, image_features):
        """배치로 메타데이터 예측"""
        if self.metadata_predictor is None:
            raise ValueError("메타데이터 예측 모델이 학습되지 않았습니다.")
        
        predicted = np.column_stack([
            self.metadata_predictor['price'].predict(image_features),
            self.metadata_predictor['views'].predict(image_features),
            self.metadata_predictor['hearts'].predict(image_features),
            self.metadata_predictor['reviews'].predict(image_features),
            self.metadata_predictor['rating'].predict(image_features),
            self.metadata_predictor['brand'].predict(image_features),
            self.metadata_predictor['category'].predict(image_features),
            self.metadata_predictor['gender'].predict(image_features)
        ])
        
        return predicted
    
    def predict_from_image(self, image_path):
        """이미지만으로 완전한 예측 수행"""
        if self.metadata_predictor is None or self.sales_predictor is None:
            raise ValueError("모델이 학습되지 않았습니다.")
        
        print(f"🔍 이미지 분석 중: {image_path}")
        
        # 1. 이미지 특성 추출
        image_features = self.extract_single_image_features(image_path).reshape(1, -1)
        
        # 2. 메타데이터 예측
        pred_price = self.metadata_predictor['price'].predict(image_features)[0]
        pred_views = max(0, int(self.metadata_predictor['views'].predict(image_features)[0]))
        pred_hearts = max(0, int(self.metadata_predictor['hearts'].predict(image_features)[0]))
        pred_reviews = max(0, int(self.metadata_predictor['reviews'].predict(image_features)[0]))
        pred_rating = max(1.0, min(5.0, self.metadata_predictor['rating'].predict(image_features)[0]))
        pred_brand_idx = int(self.metadata_predictor['brand'].predict(image_features)[0])
        pred_category_idx = int(self.metadata_predictor['category'].predict(image_features)[0])
        pred_gender_idx = int(self.metadata_predictor['gender'].predict(image_features)[0])
        
        # 인덱스를 실제 값으로 변환
        try:
            pred_brand = self.brand_encoder.inverse_transform([pred_brand_idx])[0]
        except:
            pred_brand = "Unknown"
            
        try:
            pred_category = self.category_encoder.inverse_transform([pred_category_idx])[0]
        except:
            pred_category = "Unknown"
            
        # 계층 분류를 통한 카테고리 개선 (선택적)
        try:
            if hasattr(self, 'category_hierarchy_predictor') and self.category_hierarchy_predictor is not None:
                pred_main_category_idx = self.category_hierarchy_predictor['main_category'].predict(image_features)[0]
                pred_sub_category_idx = self.category_hierarchy_predictor['sub_category'].predict(image_features)[0]
                
                pred_main_category = self.main_category_encoder.inverse_transform([pred_main_category_idx])[0]
                pred_sub_category = self.sub_category_encoder.inverse_transform([pred_sub_category_idx])[0]
                
                # 계층 분류 결과와 기존 예측 결과 비교
                hierarchy_category = f"{pred_main_category}/{pred_sub_category}"
                print(f"🔍 계층 분류 결과: {hierarchy_category}")
                print(f"🔍 기존 예측 결과: {pred_category}")
                
                # 더 정확한 예측 선택 (임시로 계층 분류 우선)
                if hierarchy_category != "Unknown/Unknown":
                    pred_category = hierarchy_category
            else:
                print("🔍 계층 분류 모델 없음 - 기존 예측 사용")
                
        except Exception as e:
            print(f"⚠️ 계층 분류 실패: {e}")
            
        try:
            pred_gender = self.gender_encoder.inverse_transform([pred_gender_idx])[0]
        except:
            pred_gender = "UNISEX"
        
        # 3. 예측된 메타데이터로 특성 벡터 생성
        metadata_vector = np.array([[pred_price, pred_views, pred_hearts, pred_reviews, 
                                   pred_rating, pred_brand_idx, pred_category_idx, pred_gender_idx]])
        
        # 4. 전체 특성 결합
        combined_features = np.hstack([image_features, metadata_vector])
        
        # 5. 판매량 예측
        sales_pred_xgb = self.sales_predictor['xgb'].predict(combined_features)[0]
        sales_pred_rf = self.sales_predictor['rf'].predict(combined_features)[0]
        sales_pred_ensemble = 0.7 * sales_pred_xgb + 0.3 * sales_pred_rf
        final_sales = int(np.expm1(sales_pred_ensemble))
        
        # 6. 감정분석 예측
        sentiment_predictions = {}
        if self.sentiment_data is not None:
            sentiment_cols = [
                '전체긍정확률', '착용감_긍정확률', '디자인_긍정확률', '가격_긍정확률',
                '품질_긍정확률', '크기_긍정확률', '소재_긍정확률', '배송_긍정확률',
                '색상_긍정확률', '스타일_긍정확률', '사이즈_긍정확률', '핏_긍정확률',
                '편안함_긍정확률', '내구성_긍정확률'
            ]
            
            for col in sentiment_cols:
                if col in self.metadata_predictor:
                    pred_value = self.metadata_predictor[col].predict(image_features)[0]
                    sentiment_predictions[col] = max(0.0, min(1.0, pred_value))
        
        # 7. CLIP 기반 제품 설명 생성
        product_description = self.generate_clip_description(image_features)
        
        # 8. 상세 분석 생성 (감정분석 포함)
        detailed_analysis = self.generate_enhanced_analysis(
            pred_price, pred_views, pred_hearts, pred_reviews, pred_rating,
            pred_brand, pred_category, pred_gender, final_sales, sentiment_predictions
        )
        
        return {
            'predicted_sales': final_sales,
            'estimated_price': int(pred_price),
            'estimated_views_1m': pred_views,
            'estimated_hearts': pred_hearts,
            'estimated_reviews_count': pred_reviews,
            'estimated_rating': round(pred_rating, 1),
            'estimated_brand': pred_brand,
            'estimated_category': pred_category,
            'estimated_gender': pred_gender,
            'product_description': product_description,
            'sentiment_analysis': sentiment_predictions,
            'detailed_analysis': detailed_analysis
        }
    
    def generate_clip_description(self, image_features):
        """CLIP 기반 제품 설명 생성"""
        if self.clip_embeddings is not None:
            # 가장 유사한 CLIP 설명 찾기 (임시 구현)
            return "고품질 패션 아이템 (CLIP 기반 분석)"
        else:
            return "제품 이미지 기반 분석"
    
    def generate_enhanced_analysis(self, price, views, hearts, reviews, rating, 
                                 brand, category, gender, sales, sentiment_predictions):
        """강화된 상세 분석 생성 (감정분석 포함)"""
        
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
        sentiment_analysis = {}
        if sentiment_predictions:
            sentiment_analysis = {
                'customer_satisfaction': {
                    '착용감': '만족' if sentiment_predictions.get('착용감_긍정확률', 0.5) > 0.7 else '보통',
                    '디자인': '만족' if sentiment_predictions.get('디자인_긍정확률', 0.5) > 0.7 else '보통',
                    '품질': '만족' if sentiment_predictions.get('품질_긍정확률', 0.5) > 0.7 else '보통',
                    '가격': '만족' if sentiment_predictions.get('가격_긍정확률', 0.5) > 0.7 else '보통',
                    '스타일': '만족' if sentiment_predictions.get('스타일_긍정확률', 0.5) > 0.7 else '보통'
                },
                'strength_areas': [],
                'improvement_areas': []
            }
            
            # 강점과 개선 영역 분석
            for aspect, prob in sentiment_predictions.items():
                aspect_name = aspect.replace('_긍정확률', '')
                if prob > 0.75:
                    sentiment_analysis['strength_areas'].append(aspect_name)
                elif prob < 0.4:
                    sentiment_analysis['improvement_areas'].append(aspect_name)
        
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
                'target_audience': f"{gender} 타겟",
                'category_performance': f"{category} 카테고리"
            },
            'sentiment_analysis': sentiment_analysis,
            'recommendation': {
                'launch_decision': '추천' if sales > 1000 else '신중 검토',
                'marketing_focus': '품질 강조' if rating > 4.0 else '가격 경쟁력',
                'risk_level': '낮음' if sales > 1500 else '보통',
                'key_selling_points': sentiment_analysis.get('strength_areas', []),
                'improvement_needed': sentiment_analysis.get('improvement_areas', [])
            }
        }
    
    def save_model(self, filepath):
        """실무용 모델 저장"""
        if self.metadata_predictor is None or self.sales_predictor is None:
            raise ValueError("저장할 모델이 없습니다.")
        
        base_path = os.path.splitext(filepath)[0]
        
        # 메타데이터 예측 모델들 저장
        metadata_path = f"{base_path}_metadata_predictors.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata_predictor, f)
        
        # 판매량 예측 모델들 저장
        sales_xgb_path = f"{base_path}_sales_xgb.json"
        self.sales_predictor['xgb'].save_model(sales_xgb_path)
        
        sales_rf_path = f"{base_path}_sales_rf.pkl"
        with open(sales_rf_path, 'wb') as f:
            pickle.dump(self.sales_predictor['rf'], f)
        
        # 인코더들 저장
        encoders_path = f"{base_path}_encoders.pkl"
        encoders = {
            'brand_encoder': self.brand_encoder,
            'category_encoder': self.category_encoder,
            'gender_encoder': self.gender_encoder,
            'main_category_encoder': self.main_category_encoder,
            'sub_category_encoder': self.sub_category_encoder
        }
        with open(encoders_path, 'wb') as f:
            pickle.dump(encoders, f)
        
        print(f"✅ 실무용 모델 저장 완료:")
        print(f"  - 메타데이터 예측: {metadata_path}")
        print(f"  - 판매량 XGBoost: {sales_xgb_path}")
        print(f"  - 판매량 RandomForest: {sales_rf_path}")
        print(f"  - 인코더들: {encoders_path}")
    
    def load_model(self, filepath):
        """실무용 모델 로드"""
        base_path = os.path.splitext(filepath)[0]
        
        # 메타데이터 예측 모델들 로드
        metadata_path = f"{base_path}_metadata_predictors.pkl"
        with open(metadata_path, 'rb') as f:
            self.metadata_predictor = pickle.load(f)
        
        # 판매량 예측 모델들 로드
        sales_xgb_path = f"{base_path}_sales_xgb.json"
        xgb_model = xgb.XGBRegressor()
        xgb_model.load_model(sales_xgb_path)
        
        sales_rf_path = f"{base_path}_sales_rf.pkl"
        with open(sales_rf_path, 'rb') as f:
            rf_model = pickle.load(f)
        
        self.sales_predictor = {'xgb': xgb_model, 'rf': rf_model}
        
        # 인코더들 로드
        encoders_path = f"{base_path}_encoders.pkl"
        with open(encoders_path, 'rb') as f:
            encoders = pickle.load(f)
        
        self.brand_encoder = encoders['brand_encoder']
        self.category_encoder = encoders['category_encoder']
        self.gender_encoder = encoders['gender_encoder']
        self.main_category_encoder = encoders.get('main_category_encoder', None)
        self.sub_category_encoder = encoders.get('sub_category_encoder', None)
        
        # CLIP 임베딩 로드 (예측 시 사용)
        try:
            clip_df = pd.read_csv(os.path.join(self.data_path, "caption(fashion-clip)_embedding.csv"))
            print(f"✅ CLIP 임베딩 로드: {clip_df.shape}")
            self.clip_embeddings = clip_df
        except:
            print("⚠️ CLIP 임베딩 파일 없음")
            self.clip_embeddings = None
        
        # 이미지 임베딩 로드 (예측 시 사용)
        try:
            img_emb_df = pd.read_csv(os.path.join(self.data_path, "image_embedding.csv"))
            print(f"✅ 이미지 임베딩 로드: {img_emb_df.shape}")
            self.image_embeddings = img_emb_df
        except:
            print("⚠️ 이미지 임베딩 파일 없음")
            self.image_embeddings = None
        
        # 감정분석 데이터 로드 (예측 시 사용)
        try:
            sentiment_df = pd.read_csv(os.path.join(self.data_path, "reviews_with_ai_sentiment_analysis.csv"))
            print(f"✅ 감정분석 데이터 로드: {sentiment_df.shape}")
            
            # product_id별 감정 점수 집계
            sentiment_cols = [
                '전체긍정확률', '착용감_긍정확률', '디자인_긍정확률', '가격_긍정확률',
                '품질_긍정확률', '크기_긍정확률', '소재_긍정확률', '배송_긍정확률',
                '색상_긍정확률', '스타일_긍정확률', '사이즈_긍정확률', '핏_긍정확률',
                '편안함_긍정확률', '내구성_긍정확률'
            ]
            
            sentiment_agg = sentiment_df.groupby('product_id')[sentiment_cols].mean().reset_index()
            self.sentiment_data = sentiment_agg
            print(f"✅ 감정분석 집계 완료: {sentiment_agg.shape}")
        except Exception as e:
            print(f"⚠️ 감정분석 데이터 로드 실패: {e}")
            self.sentiment_data = None
        
        # 이미지 모델 설정
        self.setup_image_model()
        
        # CLIP 모델 설정 (유사도 검색용)
        self.setup_clip_model()
        
        print(f"✅ 실무용 모델 로드 완료!")


def main():
    """실무용 모델 학습 실행"""
    print("🚀 실무용 판매량 예측 모델 학습 시작!")
    
    # 모델 생성
    model = PracticalSalesPredictionModel()
    
    # 데이터 로드
    model.load_data()
    
    # 학습 데이터 생성
    image_features, data = model.create_training_data()
    
    # 1단계: 메타데이터 예측 모델 학습
    model.train_metadata_predictor(image_features, data)
    
    # 2단계: 판매량 예측 모델 학습
    performance = model.train_sales_predictor(image_features, data)
    
    # 모델 저장
    model.save_model("predict/practical_sales_prediction_model.pkl")
    
    print("✅ 실무용 모델 학습 완료!")
    print(f"📊 최종 성능: MAE={performance['mae']:.2f}, R²={performance['r2']:.4f}")
    
    return model


if __name__ == "__main__":
    try:
        model = main()
        
        # 테스트 예측 (예시)
        # result = model.predict_from_image("test_image.jpg")
        # print("🔍 테스트 예측 결과:", result)
        
    except Exception as e:
        print(f"❌ 오류 발생: {str(e)}")
        print("데이터 파일과 이미지 폴더를 확인해주세요.")
