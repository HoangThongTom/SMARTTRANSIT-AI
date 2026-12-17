"""
SmartTransit AI — AI Predictor
Load model đã train và thực hiện dự báo kẹt xe.
Hỗ trợ: Random Forest, XGBoost, LightGBM (.joblib) và LSTM/GRU (.onnx).
"""

import json
import numpy as np
import joblib
from pathlib import Path
from loguru import logger
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List

from shared.features import (
    FEATURE_COLS,
    WEATHER_MAP,
    CONGESTION_LABELS,
    CONGESTION_COLORS,
    SPEED_ESTIMATES,
)

# ONNX Runtime for DL models
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    logger.warning("onnxruntime chưa cài đặt, không thể dùng model DL (.onnx)")


# ─────────────────────────────────────────────────────────────
# SCHEMA INPUT
# ─────────────────────────────────────────────────────────────
class PredictionInput(BaseModel):
    segment_id: str = Field(..., json_schema_extra={"example": "Q1_NTH_001"})
    hour: int = Field(..., ge=0, le=23, json_schema_extra={"example": 17})
    day_of_week: int = Field(..., ge=0, le=6, json_schema_extra={"example": 2}, description="0=Thứ 2, 6=Chủ nhật")
    month: int = Field(..., ge=1, le=12, json_schema_extra={"example": 6})
    is_holiday: bool = Field(False, json_schema_extra={"example": False})
    weather_condition: str = Field("clear", json_schema_extra={"example": "rain"}, description="clear/rain/heavy_rain/fog")
    vehicle_count: Optional[int] = Field(None, ge=0, json_schema_extra={"example": 450})
    lanes: int = Field(4, ge=1, le=10, json_schema_extra={"example": 4})
    # Tốc độ lịch sử. Backend tự lấy từ DB nếu để trống.
    speed_lag1h: Optional[float] = Field(None, ge=0, le=120, description="Tốc độ 1 giờ trước")
    speed_lag24h: Optional[float] = Field(None, ge=0, le=120, description="Tốc độ 24 giờ trước")
    speed_rolling3h: Optional[float] = Field(None, ge=0, le=120, description="Tốc độ trung bình 3 giờ qua")
    # Chọn model (optional): "best", "rf", "xgb", "lgbm", "lstm"
    model_name: Optional[str] = Field(None, json_schema_extra={"example": "best"}, description="Model dùng dự báo")


class PredictionInputBatch(BaseModel):
    """Input cho batch prediction với model_name chung."""
    inputs: List[PredictionInput]
    model_name: Optional[str] = Field(None, json_schema_extra={"example": "best"})


class PredictionOutput(BaseModel):
    segment_id: str
    congestion_level: int
    congestion_label: str
    congestion_color: str
    confidence: float
    probabilities: dict
    estimated_speed_kmh: float
    recommendation: str


# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────
RECOMMENDATIONS = {
    0: "✅ Đường thông thoáng, có thể di chuyển bình thường.",
    1: "🟡 Giao thông chậm. Nên xuất phát sớm 10-15 phút.",
    2: "🟠 Kẹt xe nhẹ! Hãy cân nhắc tuyến đường thay thế.",
    3: "🔴 Kẹt xe nặng! Nên đổi tuyến đường hoặc chờ thêm 30-60 phút."
}

# Model mapping
MODEL_FILES = {
    "rf": "rf_model.joblib",
    "xgb": "xgb_model.joblib",
    "lgbm": "lgbm_model.joblib",
    "lstm": "traffic_lstm.onnx",
}

MODEL_DISPLAY_NAMES = {
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
    "lstm": "LSTM (ONNX)",
}


# ─────────────────────────────────────────────────────────────
# PREDICTOR CLASS
# ─────────────────────────────────────────────────────────────
class TrafficPredictor:
    """Singleton để load và quản lý nhiều model."""

    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        
        # Models storage
        self._ml_models: Dict[str, Any] = {}      # joblib models (rf, xgb, lgbm)
        self._dl_session: Any = None              # onnxruntime session
        self._dl_input_name: str = ""
        self._dl_output_name: str = ""
        self._dl_seq_len: int = 12
        self._dl_scaler: Any = None
        self._metrics: Dict[str, Any] = {}
        self._current_model: str = "best"
        self._model_dir: Path = Path(__file__).resolve().parents[2] / "ai_core" / "models"

    def load_all(self, metrics_path: str = None):
        """Load tất cả model có sẵn và metrics."""
        MODEL_DIR = self._model_dir
        
        # Load metrics
        if metrics_path and Path(metrics_path).exists():
            with open(metrics_path) as f:
                self._metrics = json.load(f)
            logger.success(f"✅ Metrics loaded: {Path(metrics_path).name}")
        
        # Load ML models (.joblib)
        for key, fname in MODEL_FILES.items():
            if key == "lstm":
                continue
            fpath = MODEL_DIR / fname
            if fpath.exists():
                try:
                    self._ml_models[key] = joblib.load(fpath)
                    logger.success(f"✅ ML Model loaded: {fname}")
                except Exception as e:
                    logger.warning(f"⚠️  Không load được {fname}: {e}")
        
        # Load DL model (.onnx)
        if ONNX_AVAILABLE:
            lstm_path = MODEL_DIR / MODEL_FILES["lstm"]
            scaler_path = MODEL_DIR / "seq_scaler.joblib"
            if lstm_path.exists() and scaler_path.exists():
                try:
                    self._dl_session = ort.InferenceSession(str(lstm_path))
                    self._dl_input_name = self._dl_session.get_inputs()[0].name
                    self._dl_output_name = self._dl_session.get_outputs()[0].name
                    self._dl_scaler = joblib.load(scaler_path)
                    logger.success(f"✅ DL Model loaded: {MODEL_FILES['lstm']} + scaler")
                except Exception as e:
                    logger.warning(f"⚠️  Không load được DL model: {e}")
            else:
                logger.info("ℹ️  DL model (.onnx) hoặc scaler chưa có, bỏ qua")
        
        # Determine best model from metrics
        self._current_model = self._get_best_model()
        logger.info(f"🎯 Default model: {self._current_model} ({MODEL_DISPLAY_NAMES.get(self._current_model, 'Unknown')})")
        
        return self

    def _get_best_model(self) -> str:
        """Xác định model tốt nhất từ metrics."""
        if not self._metrics:
            return "rf"
        
        comparison = self._metrics.get("comparison", {})
        best_name = self._metrics.get("best_model")
        
        if best_name and best_name in comparison:
            # Kiểm tra model này có load được không
            if best_name in self._ml_models or (best_name.startswith("dl_") and self._dl_session):
                return best_name
        
        # Fallback: chọn model có f1_weighted cao nhất trong các model đã load
        best_f1 = -1
        best_key = "rf"
        for key, val in comparison.items():
            if key in self._ml_models or (key.startswith("dl_") and self._dl_session):
                f1 = val.get("f1_weighted", 0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_key = key
        
        return best_key

    def set_model(self, model_name: str):
        """Đặt model hiện tại để dự báo."""
        if model_name == "best":
            self._current_model = self._get_best_model()
        elif model_name in self._ml_models:
            self._current_model = model_name
        elif model_name == "lstm" and self._dl_session:
            self._current_model = "lstm"
        else:
            # Try with dl_ prefix
            dl_key = f"dl_{model_name}" if not model_name.startswith("dl_") else model_name
            if dl_key in self._metrics.get("comparison", {}) and self._dl_session:
                self._current_model = "lstm"
            else:
                raise ValueError(f"Model '{model_name}' không khả dụng. Các model: {self.get_available_models()}")
        
        logger.info(f"🔄 Switched to model: {self._current_model}")

    def get_available_models(self) -> List[str]:
        """Danh sách model có sẵn."""
        available = list(self._ml_models.keys())
        if self._dl_session:
            available.append("lstm")
        return available

    @property
    def is_loaded(self) -> bool:
        return bool(self._ml_models or self._dl_session)

    @property
    def current_model_name(self) -> str:
        return self._current_model

    @property
    def current_model_display(self) -> str:
        return MODEL_DISPLAY_NAMES.get(self._current_model, self._current_model)

    # ─────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING
    # ─────────────────────────────────────────────────────────────
    def _fallback_speed(self, hour: int, dow: int) -> float:
        prob = self._estimate_congestion_prob(hour, dow)
        if prob < 0.3:
            return 55.0
        if prob < 0.6:
            return 30.0
        return 12.0

    def _estimate_congestion_prob(self, hour: int, dow: int) -> float:
        pattern = {
            6: 0.45, 7: 0.85, 8: 0.75, 9: 0.55,
            10: 0.35, 11: 0.30, 12: 0.45, 13: 0.40,
            14: 0.30, 15: 0.35, 16: 0.65, 17: 0.90,
            18: 0.85, 19: 0.65, 20: 0.45, 21: 0.35,
        }
        base = pattern.get(hour, 0.10)
        if dow >= 5:
            base *= 0.65
        return base

    def _build_feature_vector(self, inp: PredictionInput) -> np.ndarray:
        """Chuyển input thành vector features (1, n_features) cho ML models."""
        is_weekend = int(inp.day_of_week >= 5)
        is_rush_hour = int((6 <= inp.hour <= 8) or (16 <= inp.hour <= 19))
        weather_enc = WEATHER_MAP.get(inp.weather_condition, 0)

        fallback = self._fallback_speed(inp.hour, inp.day_of_week)
        lag1h = inp.speed_lag1h if inp.speed_lag1h is not None else fallback
        lag24h = inp.speed_lag24h if inp.speed_lag24h is not None else fallback
        rolling3h = inp.speed_rolling3h if inp.speed_rolling3h is not None else fallback
        vehicle_count = inp.vehicle_count if inp.vehicle_count is not None else 300

        values = {
            "hour": inp.hour,
            "day_of_week": inp.day_of_week,
            "month": inp.month,
            "is_holiday": int(inp.is_holiday),
            "is_weekend": is_weekend,
            "is_rush_hour": is_rush_hour,
            "weather_encoded": weather_enc,
            "vehicle_count": vehicle_count,
            "hour_sin": np.sin(2 * np.pi * inp.hour / 24),
            "hour_cos": np.cos(2 * np.pi * inp.hour / 24),
            "dow_sin": np.sin(2 * np.pi * inp.day_of_week / 7),
            "dow_cos": np.cos(2 * np.pi * inp.day_of_week / 7),
            "month_sin": np.sin(2 * np.pi * inp.month / 12),
            "month_cos": np.cos(2 * np.pi * inp.month / 12),
            "speed_lag1h": lag1h,
            "speed_lag24h": lag24h,
            "speed_rolling3h": rolling3h,
            "lanes": inp.lanes,
        }
        vector = [values[col] for col in FEATURE_COLS]
        return np.array(vector, dtype=np.float32).reshape(1, -1)

    def _build_sequence_from_history(self, db, segment_id: str, seq_len: int = 12) -> Optional[np.ndarray]:
        """
        Lấy seq_len bản ghi lịch sử gần nhất từ DB để tạo sequence cho LSTM.
        Trả về shape (1, seq_len, n_features) đã scaled.
        """
        if not self._dl_scaler:
            return None
        
        try:
            from sqlalchemy import text
            rows = db.execute(text("""
                SELECT hour, day_of_week, month, is_holiday, weather_condition,
                       vehicle_count, lanes, avg_speed_kmh
                FROM traffic_records
                WHERE segment_id = :sid AND avg_speed_kmh IS NOT NULL
                  AND recorded_at <= NOW()
                ORDER BY recorded_at DESC
                LIMIT :limit
            """), {"sid": segment_id, "limit": seq_len}).mappings().all()
        except Exception as e:
            logger.warning(f"Không lấy được lịch sử cho LSTM {segment_id}: {e}")
            return None
        
        if len(rows) < seq_len:
            return None
        
        # Đảo ngược để từ cũ -> mới
        rows = list(reversed(rows))
        
        # Build feature vectors
        seq_data = []
        for row in rows:
            is_weekend = int(row["day_of_week"] >= 5)
            is_rush_hour = int((6 <= row["hour"] <= 8) or (16 <= row["hour"] <= 19))
            weather_enc = WEATHER_MAP.get(row["weather_condition"], 0)
            vehicle_count = row["vehicle_count"] if row["vehicle_count"] is not None else 300
            
            vals = {
                "hour": row["hour"],
                "day_of_week": row["day_of_week"],
                "month": row["month"],
                "is_holiday": int(row["is_holiday"]),
                "is_weekend": is_weekend,
                "is_rush_hour": is_rush_hour,
                "weather_encoded": weather_enc,
                "vehicle_count": vehicle_count,
                "hour_sin": np.sin(2 * np.pi * row["hour"] / 24),
                "hour_cos": np.cos(2 * np.pi * row["hour"] / 24),
                "dow_sin": np.sin(2 * np.pi * row["day_of_week"] / 7),
                "dow_cos": np.cos(2 * np.pi * row["day_of_week"] / 7),
                "month_sin": np.sin(2 * np.pi * row["month"] / 12),
                "month_cos": np.cos(2 * np.pi * row["month"] / 12),
                "speed_lag1h": row["avg_speed_kmh"],
                "speed_lag24h": row["avg_speed_kmh"],
                "speed_rolling3h": row["avg_speed_kmh"],
                "lanes": row["lanes"],
            }
            seq_data.append([vals[col] for col in FEATURE_COLS])
        
        # Scale
        seq_array = np.array(seq_data, dtype=np.float32)  # (seq_len, n_features)
        seq_scaled = self._dl_scaler.transform(seq_array)
        return seq_scaled.reshape(1, seq_len, -1)  # (1, seq_len, n_features)

    # ─────────────────────────────────────────────────────────────
    # PREDICTION
    # ─────────────────────────────────────────────────────────────
    def predict(self, inp: PredictionInput, db=None) -> PredictionOutput:
        """Thực hiện dự báo với model hiện tại."""
        if not self.is_loaded:
            raise RuntimeError("Model chưa được load. Gọi predictor.load_all() trước.")
        
        # Nếu input chỉ định model_name, tạm chuyển
        original_model = self._current_model
        if inp.model_name and inp.model_name != "best":
            try:
                self.set_model(inp.model_name)
            except ValueError as e:
                logger.warning(f"{e}, dùng model mặc định")
        
        try:
            # LSTM model
            if self._current_model == "lstm":
                return self._predict_lstm(inp, db)
            
            # ML models (RF, XGB, LGBM)
            model = self._ml_models[self._current_model]
            X = self._build_feature_vector(inp)
            predicted_level = int(model.predict(X)[0])
            
            # predict_proba
            if hasattr(model, "predict_proba"):
                raw_probs = model.predict_proba(X)[0]
            else:
                # fallback nếu không có predict_proba
                raw_probs = np.zeros(4)
                raw_probs[predicted_level] = 1.0
            
            # Ghép xác suất với đúng nhãn lớp
            class_probs = {
                int(cls): float(p)
                for cls, p in zip(model.classes_, raw_probs)
            }
            confidence = class_probs.get(predicted_level, 0.0)
            
            speed_min, speed_max = SPEED_ESTIMATES[predicted_level]
            estimated_speed = (speed_min + speed_max) / 2
            
            return PredictionOutput(
                segment_id=inp.segment_id,
                congestion_level=predicted_level,
                congestion_label=CONGESTION_LABELS[predicted_level],
                congestion_color=CONGESTION_COLORS[predicted_level],
                confidence=round(confidence, 3),
                probabilities={
                    CONGESTION_LABELS[i]: round(class_probs.get(i, 0.0), 3)
                    for i in range(4)
                },
                estimated_speed_kmh=round(estimated_speed, 1),
                recommendation=RECOMMENDATIONS[predicted_level],
            )
        finally:
            # Restore original model
            self._current_model = original_model

    def _predict_lstm(self, inp: PredictionInput, db) -> PredictionOutput:
        """Dự báo bằng LSTM ONNX model."""
        if not self._dl_session or not self._dl_scaler:
            raise RuntimeError("LSTM model chưa được load")
        
        # Lấy sequence từ DB
        seq = self._build_sequence_from_history(db, inp.segment_id, self._dl_seq_len)
        if seq is None:
            # Fallback: tạo sequence giả lập từ feature vector hiện tại
            X_single = self._build_feature_vector(inp)  # (1, n_features)
            seq = np.tile(X_single, (1, self._dl_seq_len, 1))  # (1, seq_len, n_features)
            logger.warning(f"Không đủ lịch sử cho {inp.segment_id}, dùng fallback sequence")
        
        # Run inference
        outputs = self._dl_session.run([self._dl_output_name], {self._dl_input_name: seq})
        logits = outputs[0]  # (1, 4)
        
        # Softmax
        probs = np.exp(logits[0]) / np.sum(np.exp(logits[0]))
        predicted_level = int(np.argmax(probs))
        confidence = float(probs[predicted_level])
        
        speed_min, speed_max = SPEED_ESTIMATES[predicted_level]
        estimated_speed = (speed_min + speed_max) / 2
        
        return PredictionOutput(
            segment_id=inp.segment_id,
            congestion_level=predicted_level,
            congestion_label=CONGESTION_LABELS[predicted_level],
            congestion_color=CONGESTION_COLORS[predicted_level],
            confidence=round(confidence, 3),
            probabilities={
                CONGESTION_LABELS[i]: round(float(probs[i]), 3)
                for i in range(4)
            },
            estimated_speed_kmh=round(estimated_speed, 1),
            recommendation=RECOMMENDATIONS[predicted_level],
        )

    def predict_batch(self, inputs: List[PredictionInput], db, model_name: str = None) -> List[Dict]:
        """Batch prediction."""
        original_model = self._current_model
        if model_name:
            try:
                self.set_model(model_name)
            except ValueError as e:
                logger.warning(f"{e}, dùng model mặc định")
        
        results = []
        for inp in inputs:
            try:
                res = self.predict(inp, db)
                results.append(res.model_dump())
            except Exception as e:
                results.append({"segment_id": inp.segment_id, "error": str(e)})
        
        self._current_model = original_model
        return results

    @property
    def model_info(self) -> dict:
        """Thông tin model hiện tại + danh sách model khả dụng + comparison."""
        available = self.get_available_models()
        
        info = {
            "loaded": self.is_loaded,
            "current_model": self._current_model,
            "current_model_display": self.current_model_display,
            "available_models": {
                key: MODEL_DISPLAY_NAMES.get(key, key) for key in available
            },
            "feature_names": FEATURE_COLS,
            "metrics": self._metrics,
        }
        return info


# Global singleton
predictor = TrafficPredictor()