"""
SmartTransit AI — Test cơ bản cho Predictor và shared features.
Chạy: pytest tests -q (không cần database hay model đã train).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.Predictor import TrafficPredictor, PredictionInput  # noqa: E402
from shared.features import FEATURE_COLS  # noqa: E402


def make_input(**overrides):
    base = dict(
        segment_id="Q1_NTH_001",
        hour=17,
        day_of_week=2,
        month=6,
        weather_condition="rain",
        lanes=4,
        vehicle_count=500,
        speed_lag1h=10.0,
        speed_lag24h=20.0,
        speed_rolling3h=15.0,
    )
    base.update(overrides)
    return PredictionInput(**base)


def test_feature_vector_matches_feature_cols_order():
    predictor = TrafficPredictor()
    vec = predictor._build_feature_vector(make_input())
    assert vec.shape == (1, len(FEATURE_COLS))

    # vehicle_count phải nằm đúng vị trí cột, không bị đổi chỗ với tốc độ
    assert vec[0, FEATURE_COLS.index("vehicle_count")] == 500
    assert vec[0, FEATURE_COLS.index("weather_encoded")] == 2  # rain
    assert vec[0, FEATURE_COLS.index("lanes")] == 4


def test_lag_features_use_history_not_current_speed():
    predictor = TrafficPredictor()
    vec = predictor._build_feature_vector(make_input(speed_lag1h=10.0, speed_lag24h=20.0, speed_rolling3h=15.0))
    assert vec[0, FEATURE_COLS.index("speed_lag1h")] == 10.0
    assert vec[0, FEATURE_COLS.index("speed_lag24h")] == 20.0
    assert vec[0, FEATURE_COLS.index("speed_rolling3h")] == 15.0


def test_missing_lags_fall_back_to_estimated_speed():
    predictor = TrafficPredictor()
    vec = predictor._build_feature_vector(make_input(speed_lag1h=None, speed_lag24h=None, speed_rolling3h=None))
    # Giờ 17 ngày thường là cao điểm -> ước lượng 12 km/h, cả 3 lag giống nhau
    assert vec[0, FEATURE_COLS.index("speed_lag1h")] == 12.0
    assert vec[0, FEATURE_COLS.index("speed_lag24h")] == 12.0
    assert vec[0, FEATURE_COLS.index("speed_rolling3h")] == 12.0


def test_predict_raises_without_model():
    predictor = TrafficPredictor()
    predictor._model = None
    try:
        predictor.predict(make_input())
    except RuntimeError:
        return
    raise AssertionError("predict() phải báo lỗi khi model chưa load")
