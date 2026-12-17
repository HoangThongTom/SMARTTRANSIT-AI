"""
SmartTransit AI — AI Predictor
Load model đã train và thực hiện dự báo kẹt xe.
"""

import json
import numpy as np
import joblib
from pathlib import Path
from loguru import logger
from pydantic import BaseModel, Field
from typing import Optional

from shared.features import (
    FEATURE_COLS,
    WEATHER_MAP,
    CONGESTION_LABELS,
    CONGESTION_COLORS,
    SPEED_ESTIMATES,
)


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


# ─────────────────────────────────────────────────────────────
# PREDICTOR CLASS
# ─────────────────────────────────────────────────────────────
class TrafficPredictor:
    """Singleton để load model 1 lần dùng nhiều lần."""

    _instance = None
    _model = None
    _metrics = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load(self, model_path: str, metrics_path: str = None):
        """Load model và metadata."""
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model không tìm thấy: {model_path}")

        self._model = joblib.load(model_path)

        if metrics_path and Path(metrics_path).exists():
            with open(metrics_path) as f:
                self._metrics = json.load(f)

        logger.success(f"✅ Model loaded: {model_path.name}")
        return self

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _fallback_speed(self, hour: int, dow: int) -> float:
        """Tốc độ ước lượng theo giờ, dùng khi không có lịch sử trong DB."""
        prob = self._estimate_congestion_prob(hour, dow)
        if prob < 0.3:
            return 55.0
        if prob < 0.6:
            return 30.0
        return 12.0

    def _estimate_congestion_prob(self, hour: int, dow: int) -> float:
        """Ước lượng xác suất kẹt theo giờ (backup khi không có speed)."""
        pattern = {
            6: 0.45, 7: 0.85, 8: 0.75, 9: 0.55,
            10: 0.35, 11: 0.30, 12: 0.45, 13: 0.40,
            14: 0.30, 15: 0.35, 16: 0.65, 17: 0.90,
            18: 0.85, 19: 0.65, 20: 0.45, 21: 0.35,
        }
        base = pattern.get(hour, 0.10)
        if dow >= 5:  # Weekend
            base *= 0.65
        return base

    def _build_feature_vector(self, inp: PredictionInput) -> np.ndarray:
        """Chuyển input thành vector features khớp đúng thứ tự FEATURE_COLS."""
        is_weekend = int(inp.day_of_week >= 5)
        is_rush_hour = int((6 <= inp.hour <= 8) or (16 <= inp.hour <= 19))
        weather_enc = WEATHER_MAP.get(inp.weather_condition, 0)

        # Không có lịch sử thì ước lượng theo giờ, không dùng tốc độ hiện tại.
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
        return np.array(vector, dtype=float).reshape(1, -1)

    def predict(self, inp: PredictionInput) -> PredictionOutput:
        """Thực hiện dự báo."""
        if not self.is_loaded:
            raise RuntimeError("Model chưa được load. Gọi predictor.load() trước.")

        X = self._build_feature_vector(inp)
        predicted_level = int(self._model.predict(X)[0])
        raw_probs = self._model.predict_proba(X)[0]

        # Ghép xác suất với đúng nhãn lớp của model (tránh lệch thứ tự).
        class_probs = {
            int(cls): float(p)
            for cls, p in zip(self._model.classes_, raw_probs)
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

    @property
    def model_info(self) -> dict:
        return {
            "loaded": self.is_loaded,
            "model_type": type(self._model).__name__ if self._model else None,
            "n_features": getattr(self._model, "n_features_in_", None),
            "feature_names": FEATURE_COLS,
            "metrics": self._metrics,
        }


# Global singleton
predictor = TrafficPredictor()
