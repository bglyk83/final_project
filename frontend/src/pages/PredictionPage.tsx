import React, { useState, useEffect } from "react";
import {
  Box,
  Card,
  CardContent,
  Typography,
  Button,
  Grid,
  Chip,
  Paper,
  Alert,
  CircularProgress,
  List,
  ListItem,
  ListItemText,
  ListItemIcon,
  IconButton,
  Fade,
  LinearProgress,
  styled,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  ImageList,
  ImageListItem,
  ImageListItemBar,
} from "@mui/material";
import {
  Analytics,
  Send,
  History,
  Collections,
  Image as ImageIcon,
  AutoAwesome,
  Refresh,
  CloudUpload,
  Clear,
  TrendingUp,
  AttachMoney,
  Star,
  Visibility,
  Favorite,
  Reviews,
  ZoomIn,
} from "@mui/icons-material";
import { useAuth } from "../contexts/AuthContext";
import { predictSalesFromImage, PredictionResult } from "../services/prediction";

// 스타일 컴포넌트
const VisuallyHiddenInput = styled("input")({
  clip: "rect(0 0 0 0)",
  clipPath: "inset(50%)",
  height: 1,
  overflow: "hidden",
  position: "absolute",
  bottom: 0,
  left: 0,
  whiteSpace: "nowrap",
  width: 1,
});

const ImagePreviewBox = styled(Box)(({ theme }) => ({
  border: `2px dashed ${theme.palette.divider}`,
  borderRadius: theme.shape.borderRadius,
  padding: theme.spacing(4),
  textAlign: "center",
  backgroundColor: theme.palette.background.default,
  cursor: "pointer",
  transition: "all 0.3s ease",
  "&:hover": {
    borderColor: theme.palette.primary.main,
    backgroundColor: theme.palette.action.hover,
  },
  display: "flex",
  flexDirection: "column",
}));

// 예측 결과 타입 확장
interface PredictionResultWithImage extends PredictionResult {
  imageFile: File;
  imagePreview: string;
  filename: string;
}

const PredictionPage: React.FC = () => {
  const { user } = useAuth();
  const [isLoading, setIsLoading] = useState(false);
  const [results, setResults] = useState<PredictionResultWithImage[]>([]);
  const [recentPredictions, setRecentPredictions] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  const [hasPredicted, setHasPredicted] = useState(false);
  const [uploadedImages, setUploadedImages] = useState<File[]>([]);
  const [imagePreviews, setImagePreviews] = useState<string[]>([]);
  const [selectedResult, setSelectedResult] = useState<PredictionResultWithImage | null>(null);
  const [detailModalOpen, setDetailModalOpen] = useState(false);

  // 컴포넌트 마운트 시 최근 예측 기록 로드
  useEffect(() => {
    if (user?.id) {
      loadRecentPredictions();
    }
  }, [user?.id]);

  const loadRecentPredictions = () => {
    try {
      const saved = localStorage.getItem("recentPredictions");
      if (saved) {
        setRecentPredictions(JSON.parse(saved));
      }
    } catch (error) {
      console.error("Failed to load recent predictions:", error);
    }
  };

  const handleSubmit = async () => {
    if (uploadedImages.length === 0 || !user?.id) return;

    setIsLoading(true);
    setError(null);
    setProgress(0);
    setResults([]);

    // 진행률 시뮬레이션
    const progressInterval = setInterval(() => {
      setProgress((prev) => {
        if (prev >= 90) return prev;
        return prev + Math.random() * 10;
      });
    }, 200);

    try {
      const predictionResults: PredictionResultWithImage[] = [];
      
      // 각 이미지에 대해 예측 수행
      for (let i = 0; i < uploadedImages.length; i++) {
        const image = uploadedImages[i];
        const preview = imagePreviews[i];
        
        try {
          const data = await predictSalesFromImage(image);
          
          if (data.success && data.data) {
            predictionResults.push({
              ...data.data,
              imageFile: image,
              imagePreview: preview,
              filename: image.name,
            });
          }
        } catch (error) {
          console.error(`이미지 ${image.name} 예측 실패:`, error);
        }
      }

      setResults(predictionResults);
      setProgress(100);
      setHasPredicted(true);

      // 최근 예측 목록 업데이트
      if (predictionResults.length > 0) {
        const newPrediction = {
          id: Date.now().toString(),
          filename: `${uploadedImages.length}개 이미지`,
          predicted_sales: Math.round(predictionResults.reduce((sum, r) => sum + r.predicted_sales, 0) / predictionResults.length),
          estimated_price: Math.round(predictionResults.reduce((sum, r) => sum + r.estimated_price, 0) / predictionResults.length),
          createdAt: new Date().toISOString(),
        };

        const updatedPredictions = [
          newPrediction,
          ...recentPredictions.slice(0, 8),
        ];

        setRecentPredictions(updatedPredictions);
        localStorage.setItem(
          "recentPredictions",
          JSON.stringify(updatedPredictions)
        );
      }
    } catch (error: any) {
      setError(error.message || "예측 중 오류가 발생했습니다.");
      setProgress(0);
    } finally {
      clearInterval(progressInterval);
      setIsLoading(false);
    }
  };

  const handleImageUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const files = event.target.files;
    if (files) {
      const imageFiles: File[] = [];
      const previews: string[] = [];
      
      Array.from(files).forEach((file) => {
        if (file.type.startsWith("image/")) {
          imageFiles.push(file);
          
          // 이미지 미리보기 생성
          const reader = new FileReader();
          reader.onload = (e) => {
            previews.push(e.target?.result as string);
            if (previews.length === imageFiles.length) {
              setImagePreviews([...previews]);
            }
          };
          reader.readAsDataURL(file);
        }
      });
      
      setUploadedImages(imageFiles);
    }
  };

  const handleClearImages = () => {
    setUploadedImages([]);
    setImagePreviews([]);
    setResults([]);
    setHasPredicted(false);
    setError(null);
  };

  const handleShowDetail = (result: PredictionResultWithImage) => {
    setSelectedResult(result);
    setDetailModalOpen(true);
  };

  const formatDate = (dateString: string) => {
    return new Date(dateString).toLocaleString("ko-KR");
  };

  const formatNumber = (num: number) => {
    return new Intl.NumberFormat("ko-KR").format(num);
  };

  return (
    <Box sx={{ p: 3 }}>
      {/* 헤더 */}
      <Box sx={{ mb: 4 }}>
        <Typography
          variant="h4"
          gutterBottom
          sx={{ display: "flex", alignItems: "center" }}
        >
          <Analytics sx={{ mr: 2, color: "primary.main" }} />
          제품 예측/분석
        </Typography>
        <Typography variant="body1" color="textSecondary">
          여러 이미지를 업로드하면 AI가 각 제품의 판매량, 가격, 인기도 등을 예측하고 상세 분석해드립니다
        </Typography>
      </Box>

      <Grid container spacing={3}>
        {/* 예측 입력 섹션 */}
        <Grid item xs={12} md={8}>
          <Card sx={{ mb: 3 }}>
            <CardContent>
              <Typography
                variant="h6"
                gutterBottom
                sx={{ display: "flex", alignItems: "center" }}
              >
                <Collections sx={{ mr: 1 }} />
                이미지 업로드 예측
              </Typography>

              {/* 이미지 업로드 영역 */}
              <Box sx={{ mb: 2 }}>
                {uploadedImages.length === 0 ? (
                  <ImagePreviewBox>
                    <CloudUpload
                      sx={{ fontSize: 48, color: "text.secondary", mb: 2 }}
                    />
                    <Typography
                      variant="body1"
                      color="text.secondary"
                      gutterBottom
                    >
                      예측할 이미지들을 업로드하세요
                    </Typography>
                    <Typography
                      variant="body2"
                      color="text.secondary"
                      sx={{ mb: 2 }}
                    >
                      여러 이미지를 동시에 선택할 수 있습니다 (JPG, PNG, GIF 지원)
                    </Typography>
                    <Button
                      component="label"
                      variant="contained"
                      startIcon={<CloudUpload />}
                      disabled={isLoading}
                    >
                      이미지 선택
                      <VisuallyHiddenInput
                        type="file"
                        accept="image/*"
                        multiple
                        onChange={handleImageUpload}
                      />
                    </Button>
                  </ImagePreviewBox>
                ) : (
                  <Box>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 2 }}>
                      <Typography variant="body1" color="text.secondary">
                        업로드된 이미지 ({uploadedImages.length}개)
                      </Typography>
                      <Button
                        variant="outlined"
                        size="small"
                        startIcon={<Clear />}
                        onClick={handleClearImages}
                        disabled={isLoading}
                      >
                        모두 삭제
                      </Button>
                    </Box>
                    <ImageList sx={{ width: '100%', height: 200 }} cols={3} rowHeight={164}>
                      {imagePreviews.map((preview, index) => (
                        <ImageListItem key={index}>
                          <img
                            src={preview}
                            alt={`업로드된 이미지 ${index + 1}`}
                            loading="lazy"
                            style={{ objectFit: 'cover' }}
                          />
                          <ImageListItemBar
                            title={uploadedImages[index]?.name}
                            subtitle={`${index + 1}번째 이미지`}
                            actionIcon={
                              <IconButton
                                sx={{ color: 'rgba(255, 255, 255, 0.54)' }}
                                onClick={() => {
                                  const newImages = uploadedImages.filter((_, i) => i !== index);
                                  const newPreviews = imagePreviews.filter((_, i) => i !== index);
                                  setUploadedImages(newImages);
                                  setImagePreviews(newPreviews);
                                }}
                              >
                                <Clear />
                              </IconButton>
                            }
                          />
                        </ImageListItem>
                      ))}
                    </ImageList>
                  </Box>
                )}
              </Box>

              {isLoading && (
                <Box sx={{ mb: 2 }}>
                  <Typography
                    variant="body2"
                    color="text.secondary"
                    gutterBottom
                  >
                    AI가 이미지를 분석하고 있습니다... ({Math.round(progress)}%)
                  </Typography>
                  <LinearProgress variant="determinate" value={progress} />
                </Box>
              )}

              {/* 예측 버튼 */}
              <Box sx={{ display: "flex", gap: 2, justifyContent: "center" }}>
                <Button
                  variant="contained"
                  size="large"
                  startIcon={
                    isLoading ? <CircularProgress size={20} /> : <Send />
                  }
                  onClick={handleSubmit}
                  disabled={uploadedImages.length === 0 || isLoading}
                  sx={{ px: 4 }}
                >
                  {isLoading ? "예측 중..." : "예측 시작"}
                </Button>
                <Button
                  variant="outlined"
                  startIcon={<Refresh />}
                  onClick={handleClearImages}
                  disabled={isLoading}
                >
                  초기화
                </Button>
              </Box>
            </CardContent>
          </Card>

          {/* 오류 메시지 */}
          {error && (
            <Alert
              severity="error"
              sx={{ mb: 3 }}
              onClose={() => setError(null)}
            >
              {error}
            </Alert>
          )}

          {/* 예측 결과 */}
          {results.length > 0 && hasPredicted && (
            <Fade in={true}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom sx={{ mb: 3 }}>
                    <AutoAwesome sx={{ mr: 1, color: "primary.main" }} />
                    예측 결과 ({results.length}개 이미지)
                  </Typography>

                  {/* 각 이미지별 예측 결과 */}
                  {results.map((result, index) => (
                    <Box key={index} sx={{ mb: 4, p: 2, border: '1px solid', borderColor: 'divider', borderRadius: 2 }}>
                      {/* 이미지 정보 */}
                      <Box sx={{ display: 'flex', alignItems: 'center', mb: 2 }}>
                        <img
                          src={result.imagePreview}
                          alt={result.filename}
                          style={{
                            width: 80,
                            height: 80,
                            objectFit: 'cover',
                            borderRadius: 8,
                            marginRight: 16
                          }}
                        />
                        <Box sx={{ flex: 1 }}>
                          <Typography variant="h6" gutterBottom>
                            {result.filename}
                          </Typography>
                          <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap' }}>
                            <Chip label={`브랜드: ${result.estimated_brand}`} size="small" color="primary" variant="outlined" />
                            <Chip label={`카테고리: ${result.estimated_category}`} size="small" color="secondary" variant="outlined" />
                            <Chip label={`성별: ${result.estimated_gender}`} size="small" color="info" variant="outlined" />
                          </Box>
                        </Box>
                        <Button
                          variant="contained"
                          startIcon={<ZoomIn />}
                          onClick={() => handleShowDetail(result)}
                          size="small"
                        >
                          상세 정보
                        </Button>
                      </Box>

                      {/* 주요 예측 지표 */}
                      <Grid container spacing={2}>
                        <Grid item xs={6} sm={3}>
                          <Paper sx={{ p: 2, textAlign: "center" }}>
                            <TrendingUp sx={{ fontSize: 30, color: "primary.main", mb: 1 }} />
                            <Typography variant="h5" color="primary.main" fontWeight="bold">
                              {formatNumber(result.predicted_sales)}
                            </Typography>
                            <Typography variant="body2" color="textSecondary">
                              예상 판매량
                            </Typography>
                          </Paper>
                        </Grid>
                        <Grid item xs={6} sm={3}>
                          <Paper sx={{ p: 2, textAlign: "center" }}>
                            <AttachMoney sx={{ fontSize: 30, color: "success.main", mb: 1 }} />
                            <Typography variant="h5" color="success.main" fontWeight="bold">
                              {formatNumber(result.estimated_price)}
                            </Typography>
                            <Typography variant="body2" color="textSecondary">
                              예상 가격
                            </Typography>
                          </Paper>
                        </Grid>
                        <Grid item xs={6} sm={3}>
                          <Paper sx={{ p: 2, textAlign: "center" }}>
                            <Star sx={{ fontSize: 30, color: "warning.main", mb: 1 }} />
                            <Typography variant="h5" color="warning.main" fontWeight="bold">
                              {result.estimated_rating}
                            </Typography>
                            <Typography variant="body2" color="textSecondary">
                              예상 평점
                            </Typography>
                          </Paper>
                        </Grid>
                        <Grid item xs={6} sm={3}>
                          <Paper sx={{ p: 2, textAlign: "center" }}>
                            <Visibility sx={{ fontSize: 30, color: "info.main", mb: 1 }} />
                            <Typography variant="h5" color="info.main" fontWeight="bold">
                              {formatNumber(result.estimated_views_1m)}
                            </Typography>
                            <Typography variant="body2" color="textSecondary">
                              예상 조회수
                            </Typography>
                          </Paper>
                        </Grid>
                      </Grid>

                      {/* 감정분석 미리보기 */}
                      <Box sx={{ mt: 2 }}>
                        <Typography variant="subtitle2" gutterBottom>
                          감정분석 (상위 3개)
                        </Typography>
                        <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap' }}>
                          {Object.entries(result.sentiment_analysis)
                            .sort(([, a], [, b]) => b - a)
                            .slice(0, 3)
                            .map(([aspect, probability]) => (
                              <Chip
                                key={aspect}
                                label={`${aspect.replace('_긍정확률', '')}: ${Math.round(probability * 100)}%`}
                                size="small"
                                color="default"
                                variant="outlined"
                              />
                            ))}
                        </Box>
                      </Box>
                    </Box>
                  ))}
                </CardContent>
              </Card>
            </Fade>
          )}
        </Grid>

        {/* 최근 예측 기록 */}
        <Grid item xs={12} md={4}>
          <Card>
            <CardContent>
              <Typography
                variant="h6"
                gutterBottom
                sx={{ display: "flex", alignItems: "center" }}
              >
                <History sx={{ mr: 1 }} />
                최근 예측 기록
              </Typography>
              {recentPredictions.length === 0 ? (
                <Typography variant="body2" color="textSecondary">
                  아직 예측 기록이 없습니다.
                </Typography>
              ) : (
                <List>
                  {recentPredictions.map((prediction, index) => (
                    <ListItem key={prediction.id} divider={index < recentPredictions.length - 1}>
                      <ListItemIcon>
                        <ImageIcon color="primary" />
                      </ListItemIcon>
                      <ListItemText
                        primary={prediction.filename}
                        secondary={
                          <Box>
                            <Typography variant="body2" color="textSecondary">
                              판매량: {formatNumber(prediction.predicted_sales)}개
                            </Typography>
                            <Typography variant="body2" color="textSecondary">
                              가격: {formatNumber(prediction.estimated_price)}원
                            </Typography>
                            <Typography variant="caption" color="textSecondary">
                              {formatDate(prediction.createdAt)}
                            </Typography>
                          </Box>
                        }
                      />
                    </ListItem>
                  ))}
                </List>
              )}
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* 상세 분석 모달 */}
      <Dialog
        open={detailModalOpen}
        onClose={() => setDetailModalOpen(false)}
        maxWidth="md"
        fullWidth
      >
        <DialogTitle>
          <Box sx={{ display: 'flex', alignItems: 'center' }}>
            <ZoomIn sx={{ mr: 1 }} />
            상세 분석 정보
          </Box>
        </DialogTitle>
        <DialogContent>
          {selectedResult && (
            <Box>
              {/* 이미지와 기본 정보 */}
              <Box sx={{ display: 'flex', mb: 3 }}>
                <img
                  src={selectedResult.imagePreview}
                  alt={selectedResult.filename}
                  style={{
                    width: 120,
                    height: 120,
                    objectFit: 'cover',
                    borderRadius: 8,
                    marginRight: 16
                  }}
                />
                <Box sx={{ flex: 1 }}>
                  <Typography variant="h6" gutterBottom>
                    {selectedResult.filename}
                  </Typography>
                  <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap', mb: 2 }}>
                    <Chip label={`브랜드: ${selectedResult.estimated_brand}`} color="primary" variant="outlined" />
                    <Chip label={`카테고리: ${selectedResult.estimated_category}`} color="secondary" variant="outlined" />
                    <Chip label={`성별: ${selectedResult.estimated_gender}`} color="info" variant="outlined" />
                  </Box>
                </Box>
              </Box>

              {/* 상세 예측 지표 */}
              <Typography variant="h6" gutterBottom sx={{ mb: 2 }}>
                상세 예측 지표
              </Typography>
              <Grid container spacing={2} sx={{ mb: 3 }}>
                <Grid item xs={6} sm={3}>
                  <Paper sx={{ p: 2, textAlign: "center" }}>
                    <TrendingUp sx={{ fontSize: 40, color: "primary.main", mb: 1 }} />
                    <Typography variant="h4" color="primary.main" fontWeight="bold">
                      {formatNumber(selectedResult.predicted_sales)}
                    </Typography>
                    <Typography variant="body2" color="textSecondary">
                      예상 판매량 (개)
                    </Typography>
                  </Paper>
                </Grid>
                <Grid item xs={6} sm={3}>
                  <Paper sx={{ p: 2, textAlign: "center" }}>
                    <AttachMoney sx={{ fontSize: 40, color: "success.main", mb: 1 }} />
                    <Typography variant="h4" color="success.main" fontWeight="bold">
                      {formatNumber(selectedResult.estimated_price)}
                    </Typography>
                    <Typography variant="body2" color="textSecondary">
                      예상 가격 (원)
                    </Typography>
                  </Paper>
                </Grid>
                <Grid item xs={6} sm={3}>
                  <Paper sx={{ p: 2, textAlign: "center" }}>
                    <Star sx={{ fontSize: 40, color: "warning.main", mb: 1 }} />
                    <Typography variant="h4" color="warning.main" fontWeight="bold">
                      {selectedResult.estimated_rating}
                    </Typography>
                    <Typography variant="body2" color="textSecondary">
                      예상 평점 (/5.0)
                    </Typography>
                  </Paper>
                </Grid>
                <Grid item xs={6} sm={3}>
                  <Paper sx={{ p: 2, textAlign: "center" }}>
                    <Visibility sx={{ fontSize: 40, color: "info.main", mb: 1 }} />
                    <Typography variant="h4" color="info.main" fontWeight="bold">
                      {formatNumber(selectedResult.estimated_views_1m)}
                    </Typography>
                    <Typography variant="body2" color="textSecondary">
                      예상 조회수 (1개월)
                    </Typography>
                  </Paper>
                </Grid>
              </Grid>

              {/* 추가 지표 */}
              <Typography variant="h6" gutterBottom sx={{ mb: 2 }}>
                추가 지표
              </Typography>
              <Grid container spacing={2} sx={{ mb: 3 }}>
                <Grid item xs={6} sm={3}>
                  <Box sx={{ textAlign: "center", p: 2, bgcolor: "background.default", borderRadius: 1 }}>
                    <Favorite sx={{ color: "error.main", mb: 1 }} />
                    <Typography variant="h6" color="error.main">
                      {formatNumber(selectedResult.estimated_hearts)}
                    </Typography>
                    <Typography variant="body2" color="textSecondary">
                      예상 하트
                    </Typography>
                  </Box>
                </Grid>
                <Grid item xs={6} sm={3}>
                  <Box sx={{ textAlign: "center", p: 2, bgcolor: "background.default", borderRadius: 1 }}>
                    <Reviews sx={{ color: "primary.main", mb: 1 }} />
                    <Typography variant="h6" color="primary.main">
                      {formatNumber(selectedResult.estimated_reviews_count)}
                    </Typography>
                    <Typography variant="body2" color="textSecondary">
                      예상 리뷰 수
                    </Typography>
                  </Box>
                </Grid>
              </Grid>

              {/* 감정분석 결과 */}
              <Typography variant="h6" gutterBottom sx={{ mb: 2 }}>
                감정분석 결과
              </Typography>
              <Grid container spacing={1} sx={{ mb: 3 }}>
                {Object.entries(selectedResult.sentiment_analysis)
                  .sort(([, a], [, b]) => b - a)
                  .map(([aspect, probability]) => (
                    <Grid item xs={6} sm={4} md={3} key={aspect}>
                      <Box sx={{ textAlign: "center", p: 1, bgcolor: "background.default", borderRadius: 1 }}>
                        <Typography variant="body2" color="textSecondary" sx={{ mb: 0.5 }}>
                          {aspect.replace('_긍정확률', '')}
                        </Typography>
                        <Typography variant="h6" color="primary.main">
                          {Math.round(probability * 100)}%
                        </Typography>
                      </Box>
                    </Grid>
                  ))}
              </Grid>

              {/* 상세 분석 */}
              {selectedResult.detailed_analysis && (
                <Box>
                  <Typography variant="h6" gutterBottom sx={{ mb: 2 }}>
                    상세 분석
                  </Typography>
                  
                  {/* 가격 분석 */}
                  {selectedResult.detailed_analysis.price_analysis && (
                    <Paper sx={{ p: 2, mb: 2 }}>
                      <Typography variant="subtitle1" color="primary.main" gutterBottom sx={{ display: 'flex', alignItems: 'center' }}>
                        <AttachMoney sx={{ mr: 1 }} />
                        가격 분석
                      </Typography>
                      <Grid container spacing={2}>
                        <Grid item xs={4}>
                          <Typography variant="body2" color="textSecondary">세그먼트</Typography>
                          <Typography variant="body1" fontWeight="bold">{selectedResult.detailed_analysis.price_analysis.segment}</Typography>
                        </Grid>
                        <Grid item xs={4}>
                          <Typography variant="body2" color="textSecondary">설명</Typography>
                          <Typography variant="body1">{selectedResult.detailed_analysis.price_analysis.description}</Typography>
                        </Grid>
                        <Grid item xs={4}>
                          <Typography variant="body2" color="textSecondary">경쟁력</Typography>
                          <Typography variant="body1">{selectedResult.detailed_analysis.price_analysis.competitiveness}</Typography>
                        </Grid>
                      </Grid>
                    </Paper>
                  )}

                  {/* 인기도 분석 */}
                  {selectedResult.detailed_analysis.popularity_analysis && (
                    <Paper sx={{ p: 2, mb: 2 }}>
                      <Typography variant="subtitle1" color="primary.main" gutterBottom sx={{ display: 'flex', alignItems: 'center' }}>
                        <TrendingUp sx={{ mr: 1 }} />
                        인기도 분석
                      </Typography>
                      <Grid container spacing={2}>
                        <Grid item xs={4}>
                          <Typography variant="body2" color="textSecondary">점수</Typography>
                          <Typography variant="h6" color="primary.main" fontWeight="bold">{selectedResult.detailed_analysis.popularity_analysis.score}</Typography>
                        </Grid>
                        <Grid item xs={4}>
                          <Typography variant="body2" color="textSecondary">수준</Typography>
                          <Typography variant="body1">{selectedResult.detailed_analysis.popularity_analysis.level}</Typography>
                        </Grid>
                        <Grid item xs={4}>
                          <Typography variant="body2" color="textSecondary">소셜 증명</Typography>
                          <Typography variant="body1">{selectedResult.detailed_analysis.popularity_analysis.social_proof}</Typography>
                        </Grid>
                      </Grid>
                    </Paper>
                  )}

                  {/* 품질 분석 */}
                  {selectedResult.detailed_analysis.quality_analysis && (
                    <Paper sx={{ p: 2, mb: 2 }}>
                      <Typography variant="subtitle1" color="primary.main" gutterBottom sx={{ display: 'flex', alignItems: 'center' }}>
                        <Star sx={{ mr: 1 }} />
                        품질 분석
                      </Typography>
                      <Grid container spacing={2}>
                        <Grid item xs={4}>
                          <Typography variant="body2" color="textSecondary">평점 수준</Typography>
                          <Typography variant="body1" fontWeight="bold">{selectedResult.detailed_analysis.quality_analysis.rating_level}</Typography>
                        </Grid>
                        <Grid item xs={4}>
                          <Typography variant="body2" color="textSecondary">신뢰성</Typography>
                          <Typography variant="body1">{selectedResult.detailed_analysis.quality_analysis.reliability}</Typography>
                        </Grid>
                        <Grid item xs={4}>
                          <Typography variant="body2" color="textSecondary">예상 만족도</Typography>
                          <Typography variant="body1">{selectedResult.detailed_analysis.quality_analysis.expected_satisfaction}</Typography>
                        </Grid>
                      </Grid>
                    </Paper>
                  )}

                  {/* 시장 분석 */}
                  {selectedResult.detailed_analysis.market_analysis && (
                    <Paper sx={{ p: 2, mb: 2 }}>
                      <Typography variant="subtitle1" color="primary.main" gutterBottom sx={{ display: 'flex', alignItems: 'center' }}>
                        <Analytics sx={{ mr: 1 }} />
                        시장 분석
                      </Typography>
                      <Grid container spacing={2}>
                        <Grid item xs={4}>
                          <Typography variant="body2" color="textSecondary">잠재력</Typography>
                          <Typography variant="body1" fontWeight="bold">{selectedResult.detailed_analysis.market_analysis.potential}</Typography>
                        </Grid>
                        <Grid item xs={4}>
                          <Typography variant="body2" color="textSecondary">타겟</Typography>
                          <Typography variant="body1">{selectedResult.detailed_analysis.market_analysis.target_audience}</Typography>
                        </Grid>
                        <Grid item xs={4}>
                          <Typography variant="body2" color="textSecondary">카테고리</Typography>
                          <Typography variant="body1">{selectedResult.detailed_analysis.market_analysis.category_performance}</Typography>
                        </Grid>
                      </Grid>
                    </Paper>
                  )}

                  {/* 감정분석 */}
                  {selectedResult.detailed_analysis.sentiment_analysis && (
                    <Paper sx={{ p: 2, mb: 2 }}>
                      <Typography variant="subtitle1" color="primary.main" gutterBottom sx={{ display: 'flex', alignItems: 'center' }}>
                        <Reviews sx={{ mr: 1 }} />
                        감정분석
                      </Typography>
                      
                      {/* 고객 만족도 */}
                      {selectedResult.detailed_analysis.sentiment_analysis.customer_satisfaction && (
                        <Box sx={{ mb: 2 }}>
                          <Typography variant="subtitle2" gutterBottom>고객 만족도</Typography>
                          <Grid container spacing={1}>
                            {Object.entries(selectedResult.detailed_analysis.sentiment_analysis.customer_satisfaction).map(([aspect, level]: [string, any]) => (
                              <Grid item xs={6} sm={4} key={aspect}>
                                <Box sx={{ textAlign: 'center', p: 1, bgcolor: 'background.default', borderRadius: 1 }}>
                                  <Typography variant="body2" color="textSecondary">{aspect}</Typography>
                                  <Typography 
                                    variant="body1" 
                                    fontWeight="bold"
                                    color={level === '만족' ? 'success.main' : level === '불만족' ? 'error.main' : 'text.primary'}
                                  >
                                    {level}
                                  </Typography>
                                </Box>
                              </Grid>
                            ))}
                          </Grid>
                        </Box>
                      )}

                      {/* 강점 영역 */}
                      <Box>
                        <Typography variant="subtitle2" gutterBottom color="success.main">강점 영역</Typography>
                        <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5 }}>
                          {selectedResult.detailed_analysis.sentiment_analysis.strength_areas?.map((area: string, index: number) => (
                            <Chip key={index} label={area} size="small" color="success" variant="outlined" />
                          )) || <Typography variant="body2" color="textSecondary">없음</Typography>}
                        </Box>
                      </Box>
                    </Paper>
                  )}

                  {/* 추천사항 */}
                  {selectedResult.detailed_analysis.recommendation && (
                    <Paper sx={{ p: 2 }}>
                      <Typography variant="subtitle1" color="primary.main" gutterBottom sx={{ display: 'flex', alignItems: 'center' }}>
                        <AutoAwesome sx={{ mr: 1 }} />
                        추천사항
                      </Typography>
                      <Grid container spacing={2}>
                        <Grid item xs={6} sm={3}>
                          <Typography variant="body2" color="textSecondary">출시 결정</Typography>
                          <Typography variant="body1" fontWeight="bold">{selectedResult.detailed_analysis.recommendation.launch_decision}</Typography>
                        </Grid>
                        <Grid item xs={6} sm={3}>
                          <Typography variant="body2" color="textSecondary">마케팅 포커스</Typography>
                          <Typography variant="body1">{selectedResult.detailed_analysis.recommendation.marketing_focus}</Typography>
                        </Grid>
                        <Grid item xs={6} sm={3}>
                          <Typography variant="body2" color="textSecondary">리스크 수준</Typography>
                          <Typography variant="body1">{selectedResult.detailed_analysis.recommendation.risk_level}</Typography>
                        </Grid>
                        <Grid item xs={12} sm={6}>
                          <Typography variant="body2" color="textSecondary">핵심 판매 포인트</Typography>
                          <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5 }}>
                            {selectedResult.detailed_analysis.recommendation.key_selling_points?.map((point: string, index: number) => (
                              <Chip key={index} label={point} size="small" color="primary" variant="outlined" />
                            )) || <Typography variant="body2" color="textSecondary">없음</Typography>}
                          </Box>
                        </Grid>
                      </Grid>
                    </Paper>
                  )}
                </Box>
              )}
            </Box>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDetailModalOpen(false)}>
            닫기
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
};

export default PredictionPage;