"""
Sales Prediction API Routes
기존 기능과 충돌하지 않도록 독립적으로 구성
"""

from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from typing import Dict, Any
import tempfile
import os
from PIL import Image
import io

from app.services.sales_prediction import PredictionService
from app.models.sales_prediction import PredictionResponse, ModelStatusResponse

# 독립적인 라우터 생성 (기존 라우터와 충돌 방지)
router = APIRouter(prefix="/api/sales-prediction", tags=["sales-prediction"])

@router.post("/predict", response_model=PredictionResponse)
async def predict_sales_from_image(file: UploadFile = File(...)):
    """이미지 업로드로 판매량 예측"""
    try:
        # 파일 검증 (더 유연하게)
        if file.content_type and not file.content_type.startswith('image/'):
            # content_type이 있지만 image/로 시작하지 않는 경우만 거부
            raise HTTPException(status_code=400, detail="이미지 파일만 업로드할 수 있습니다.")
        
        if file.size and file.size > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="파일 크기는 10MB를 초과할 수 없습니다.")
        
        # 이미지 데이터 읽기
        await file.seek(0)
        image_data = await file.read()
        
        # PIL Image로 변환
        image = Image.open(io.BytesIO(image_data))
        
        # 이미지 형식 검증
        if image.format not in ['JPEG', 'PNG', 'WEBP']:
            raise HTTPException(status_code=400, detail="지원하지 않는 이미지 형식입니다.")
        
        # 임시 파일로 저장
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
            image.save(temp_file.name, 'JPEG', quality=95)
            temp_path = temp_file.name
        
        try:
            # 예측 수행
            prediction_service = PredictionService()
            result = prediction_service.predict_from_image(temp_path)
            
            return PredictionResponse(
                success=True,
                data=result,
                message="예측이 완료되었습니다."
            )
            
        finally:
            # 임시 파일 삭제
            if os.path.exists(temp_path):
                os.unlink(temp_path)
                
    except HTTPException:
        raise
    except Exception as e:
        print(f"예측 실패: {e}")
        raise HTTPException(status_code=500, detail=f"예측 실패: {str(e)}")

@router.get("/model-status", response_model=ModelStatusResponse)
async def get_model_status():
    """모델 상태 확인"""
    try:
        from app.services.sales_prediction import PredictProductModel
        
        model_service = PredictProductModel()
        model_info = model_service.get_model_info()
        
        if model_info["model_loaded"]:
            return ModelStatusResponse(
                model_loaded=True,
                status="ready",
                details=model_info
            )
        else:
            return ModelStatusResponse(
                model_loaded=False,
                status="not_loaded",
                details=model_info
            )
            
    except Exception as e:
        return ModelStatusResponse(
            model_loaded=False,
            status="error",
            error=str(e)
        )

@router.post("/load-model")
async def load_model():
    """모델 수동 로드"""
    try:
        from app.services.sales_prediction import PredictProductModel
        
        model_service = PredictProductModel()
        success = model_service.load_model()
        
        if success:
            return {"success": True, "message": "모델이 성공적으로 로드되었습니다."}
        else:
            return {"success": False, "message": "모델 로드에 실패했습니다."}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"모델 로드 실패: {str(e)}")
