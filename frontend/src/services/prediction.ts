import { getApiClient } from './apiClient';

// 예측 결과 타입 정의
export interface PredictionResult {
  predicted_sales: number;
  estimated_price: number;
  estimated_views_1m: number;
  estimated_hearts: number;
  estimated_reviews_count: number;
  estimated_rating: number;
  estimated_brand: string;
  estimated_category: string;
  estimated_gender: string;
  sentiment_analysis: Record<string, number>;
  detailed_analysis: {
    price_analysis: {
      segment: string;
      description: string;
      competitiveness: string;
    };
    popularity_analysis: {
      score: number;
      level: string;
      social_proof: string;
    };
    quality_analysis: {
      rating_level: string;
      reliability: string;
      expected_satisfaction: string;
    };
    market_analysis: {
      potential: string;
      target_audience: string;
      category_performance: string;
    };
    sentiment_analysis: {
      customer_satisfaction: Record<string, string>;
      strength_areas: string[];
      improvement_areas: string[];
    };
    recommendation: {
      launch_decision: string;
      marketing_focus: string;
      risk_level: string;
      key_selling_points: string[];
      improvement_needed: string[];
    };
  };
}

export interface PredictionResponse {
  success: boolean;
  data?: PredictionResult;
  message: string;
}

export interface ModelStatusResponse {
  model_loaded: boolean;
  metadata_predictor_loaded: boolean;
  sales_predictor_loaded: boolean;
  encoders_loaded: boolean;
  clip_embeddings_loaded: boolean;
  image_embeddings_loaded: boolean;
  sentiment_data_loaded: boolean;
  status: string;
  error?: string;
}

/**
 * 이미지 파일로 판매량 예측
 */
export const predictSalesFromImage = async (file: File): Promise<PredictionResponse> => {
  const formData = new FormData();
  formData.append('file', file);

  try {
    const response = await fetch('/api/sales-prediction/predict', {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      throw new Error(`예측 실패: ${response.status}`);
    }

    const data = await response.json();
    return data;
  } catch (error) {
    console.error('Prediction API error:', error);
    throw error;
  }
};

/**
 * 모델 상태 확인
 */
export const getModelStatus = async (): Promise<ModelStatusResponse> => {
  try {
    const apiClient = await getApiClient();
    const response = await apiClient.get('/sales-prediction/model-status');
    return response.data;
  } catch (error) {
    console.error('Model status API error:', error);
    throw error;
  }
};

/**
 * 모델 수동 로드
 */
export const loadModel = async (): Promise<{ status: string; message: string }> => {
  try {
    const apiClient = await getApiClient();
    const response = await apiClient.post('/sales-prediction/load-model');
    return response.data;
  } catch (error) {
    console.error('Load model API error:', error);
    throw error;
  }
};
