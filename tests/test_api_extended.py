"""
SmartTransit AI — Extended API tests with proper mocking.
Covers: /predict, /predict/batch, /realtime, /hotspots, /vision/analyze, /segments, /districts
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock, AsyncMock
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402
from app.config import get_db  # noqa: E402


# ─────────────────────────────────────────────────────────────
# HELPER: Mock SQLAlchemy result chain
# ─────────────────────────────────────────────────────────────

def make_mock_result(rows):
    """Create a mock that mimics SQLAlchemy Result -> mappings() -> all()/first() chain."""
    mock_result = MagicMock()
    mock_mappings = MagicMock()
    mock_mappings.all.return_value = rows
    mock_mappings.first.return_value = rows[0] if rows else None
    mock_result.mappings.return_value = mock_mappings
    return mock_result


# ─────────────────────────────────────────────────────────────
# TEST FIXTURES
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    """TestClient with dependency overrides for mocking DB."""
    # Create mock DB session
    mock_db = MagicMock()
    
    def override_get_db():
        try:
            yield mock_db
        finally:
            pass
    
    app.dependency_overrides[get_db] = override_get_db
    
    with TestClient(app) as test_client:
        yield test_client, mock_db
    
    app.dependency_overrides.clear()


@pytest.fixture
def mock_predictor():
    """Mock predictor to avoid loading real model."""
    from app.Predictor import predictor
    # Store original state
    original_ml_models = predictor._ml_models.copy() if hasattr(predictor, '_ml_models') else {}
    original_dl_session = predictor._dl_session
    original_current_model = predictor._current_model
    original_metrics = predictor._metrics
    
    # Create a mock model
    mock_model = MagicMock()
    mock_model.predict.return_value = [1]
    mock_model.predict_proba.return_value = [[0.1, 0.6, 0.2, 0.1]]
    mock_model.classes_ = [0, 1, 2, 3]
    mock_model.n_features_in_ = 21
    
    # Set up mock ML models
    predictor._ml_models = {"rf": mock_model, "xgb": mock_model, "lgbm": mock_model}
    predictor._dl_session = None
    predictor._current_model = "rf"
    predictor._metrics = {"accuracy": 0.85, "f1_macro": 0.83, "comparison": {}}
    
    yield predictor
    
    # Restore
    predictor._ml_models = original_ml_models
    predictor._dl_session = original_dl_session
    predictor._current_model = original_current_model
    predictor._metrics = original_metrics


@pytest.fixture
def mock_predictor_not_loaded():
    """Mock predictor as NOT loaded."""
    from app.Predictor import predictor
    original_ml_models = predictor._ml_models.copy() if hasattr(predictor, '_ml_models') else {}
    original_dl_session = predictor._dl_session
    original_current_model = predictor._current_model
    original_metrics = predictor._metrics
    
    predictor._ml_models = {}
    predictor._dl_session = None
    predictor._current_model = "rf"
    predictor._metrics = {}
    
    yield predictor
    
    # Restore
    predictor._ml_models = original_ml_models
    predictor._dl_session = original_dl_session
    predictor._current_model = original_current_model
    predictor._metrics = original_metrics


# ─────────────────────────────────────────────────────────────
# BASIC TESTS (from test_api.py)
# ─────────────────────────────────────────────────────────────

def test_root_and_health(client):
    test_client, _ = client
    resp = test_client.get("/")
    assert resp.status_code == 200
    assert resp.json()["status"] == "running"

    resp = test_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data


def test_model_info_lists_features(client):
    test_client, _ = client
    resp = test_client.get("/api/v1/model-info")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["loaded"], bool)
    assert "vehicle_count" in data["feature_names"]


# ─────────────────────────────────────────────────────────────
# /api/v1/predict tests
# ─────────────────────────────────────────────────────────────

def test_predict_endpoint_success(client, mock_predictor):
    """Test /api/v1/predict with valid input and mocked DB speed lags."""
    test_client, mock_db = client
    
    # Mock DB to return speed lags
    with patch("main._fetch_speed_lags", return_value={
        "speed_lag1h": 45.0,
        "speed_lag24h": 50.0,
        "speed_rolling3h": 48.0
    }):
        payload = {
            "segment_id": "Q1_NTH_001",
            "hour": 17,
            "day_of_week": 2,
            "month": 6,
            "weather_condition": "rain"
        }
        resp = test_client.post("/api/v1/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["segment_id"] == "Q1_NTH_001"
        assert "congestion_level" in data
        assert "congestion_label" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert "estimated_speed_kmh" in data
        assert "recommendation" in data


def test_predict_endpoint_model_not_loaded(client, mock_predictor_not_loaded):
    """Test /api/v1/predict when model is not loaded."""
    test_client, _ = client
    
    payload = {
        "segment_id": "Q1_NTH_001",
        "hour": 17,
        "day_of_week": 2,
        "month": 6,
        "weather_condition": "clear"
    }
    resp = test_client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 503
    assert "AI Model chưa sẵn sàng" in resp.json()["detail"]


def test_predict_endpoint_validation_error(client):
    """Test /api/v1/predict with invalid input (missing required fields)."""
    test_client, _ = client
    
    payload = {
        "segment_id": "Q1_NTH_001",
        # Missing required fields: hour, day_of_week, month
    }
    resp = test_client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 422


# ─────────────────────────────────────────────────────────────
# /api/v1/predict/batch tests
# ─────────────────────────────────────────────────────────────

def test_predict_batch_success(client, mock_predictor):
    """Test /api/v1/predict/batch with multiple segments."""
    test_client, mock_db = client
    
    with patch("main._fetch_speed_lags", return_value={
        "speed_lag1h": 45.0,
        "speed_lag24h": 50.0,
        "speed_rolling3h": 48.0
    }):
        payload = [
            {
                "segment_id": "Q1_NTH_001",
                "hour": 17,
                "day_of_week": 2,
                "month": 6,
                "weather_condition": "rain"
            },
            {
                "segment_id": "Q3_CMT_002",
                "hour": 8,
                "day_of_week": 1,
                "month": 6,
                "weather_condition": "clear"
            }
        ]
        resp = test_client.post("/api/v1/predict/batch", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 2
        assert len(data["predictions"]) == 2
        for pred in data["predictions"]:
            assert "segment_id" in pred
            assert "congestion_level" in pred


def test_predict_batch_too_many(client, mock_predictor):
    """Test /api/v1/predict/batch with >50 segments returns 400."""
    test_client, _ = client
    
    payload = [{"segment_id": f"SEG_{i}", "hour": 12, "day_of_week": 1, "month": 6} for i in range(51)]
    resp = test_client.post("/api/v1/predict/batch", json=payload)
    assert resp.status_code == 400
    assert "Tối đa 50 segments" in resp.json()["detail"]


def test_predict_batch_empty(client, mock_predictor):
    """Test /api/v1/predict/batch with empty list."""
    test_client, _ = client
    
    resp = test_client.post("/api/v1/predict/batch", json=[])
    assert resp.status_code == 200
    assert resp.json()["count"] == 0


# ─────────────────────────────────────────────────────────────
# /api/v1/realtime tests (mock DB)
# ─────────────────────────────────────────────────────────────

def test_realtime_endpoint(client, mock_predictor):
    """Test /api/v1/realtime with mocked DB response."""
    test_client, mock_db = client
    
    # Mock the DB execute to return fake current_traffic_status data
    mock_rows = [
        {"segment_id": "Q1_NTH_001", "street_name": "Nguyễn Thái Học", "district_code": "Q1",
         "congestion_level": 2, "avg_speed_kmh": 25.5, "status_label": "Kẹt nhẹ", "status_color": "#FFA500",
         "lat_start": 10.78, "lon_start": 106.70, "lat_end": 10.79, "lon_end": 106.71},
        {"segment_id": "Q3_CMT_002", "street_name": "Cách Mạng Tháng 8", "district_code": "Q3",
         "congestion_level": 0, "avg_speed_kmh": 55.0, "status_label": "Thông thoáng", "status_color": "#00FF00",
         "lat_start": 10.78, "lon_start": 106.68, "lat_end": 10.79, "lon_end": 106.69},
    ]
    mock_db.execute.return_value = make_mock_result(mock_rows)
    
    resp = test_client.get("/api/v1/realtime")
    assert resp.status_code == 200
    data = resp.json()
    assert "timestamp" in data
    assert "total_segments" in data
    assert "summary" in data
    assert "segments" in data
    assert data["total_segments"] == 2
    assert data["summary"]["ket_nhe"] == 1
    assert data["summary"]["thong_thoang"] == 1


def test_realtime_with_district_filter(client, mock_predictor):
    """Test /api/v1/realtime with district filter."""
    test_client, mock_db = client
    
    mock_db.execute.return_value = make_mock_result([])
    
    resp = test_client.get("/api/v1/realtime?district=Q1")
    assert resp.status_code == 200
    data = resp.json()
    assert "segments" in data


# ─────────────────────────────────────────────────────────────
# /api/v1/hotspots tests (mock DB)
# ─────────────────────────────────────────────────────────────

def test_hotspots_endpoint(client, mock_predictor):
    """Test /api/v1/hotspots with mocked DB response."""
    test_client, mock_db = client
    
    mock_rows = [
        {"segment_id": "Q1_NTH_001", "street_name": "Nguyễn Thái Học", "district_code": "Q1",
         "congestion_level": 3, "avg_speed_kmh": 10.0, "status_label": "Kẹt nặng", "status_color": "#FF0000",
         "lat_start": 10.78, "lon_start": 106.70, "lat_end": 10.79, "lon_end": 106.71},
        {"segment_id": "Q3_CMT_002", "street_name": "Cách Mạng Tháng 8", "district_code": "Q3",
         "congestion_level": 2, "avg_speed_kmh": 20.0, "status_label": "Kẹt nhẹ", "status_color": "#FFA500",
         "lat_start": 10.78, "lon_start": 106.68, "lat_end": 10.79, "lon_end": 106.69},
    ]
    mock_db.execute.return_value = make_mock_result(mock_rows)
    
    resp = test_client.get("/api/v1/hotspots?limit=5")
    assert resp.status_code == 200
    data = resp.json()
    assert "hotspots" in data
    assert len(data["hotspots"]) == 2
    # Should be ordered by congestion_level DESC
    assert data["hotspots"][0]["congestion_level"] == 3
    assert data["hotspots"][1]["congestion_level"] == 2


def test_hotspots_limit_validation(client, mock_predictor):
    """Test /api/v1/hotspots limit parameter validation."""
    test_client, _ = client
    
    # Test limit > 50
    resp = test_client.get("/api/v1/hotspots?limit=100")
    assert resp.status_code == 422
    
    # Test limit < 1
    resp = test_client.get("/api/v1/hotspots?limit=0")
    assert resp.status_code == 422


# ─────────────────────────────────────────────────────────────
# /api/v1/vision/analyze tests (mock YOLO)
# ─────────────────────────────────────────────────────────────

def test_vision_analyze_success(client, mock_predictor):
    """Test /api/v1/vision/analyze with mocked YOLO model."""
    import base64
    import numpy as np
    import cv2
    
    test_client, _ = client
    
    # Create a dummy test image
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(dummy_img, (100, 100), (200, 200), (255, 255, 255), -1)
    _, buf = cv2.imencode(".jpg", dummy_img)
    img_bytes = buf.tobytes()
    
    # Mock the analyze_image function
    with patch("main.analyze_image") as mock_analyze:
        mock_analyze.return_value = {
            "total_vehicles": 5,
            "counts": {"car": 3, "motorcycle": 2, "bus": 0, "truck": 0},
            "vehicle_density": 0.15,
            "congestion_level": 1,
            "congestion_label": "Chậm",
            "congestion_color": "#FFFF00",
            "speed_range_kmh": [30, 50],
            "estimated_vehicle_count": 125,
            "image_width": 640,
            "image_height": 480,
            "annotated_image_base64": base64.b64encode(img_bytes).decode(),
            "note": "Test note"
        }
        
        resp = test_client.post(
            "/api/v1/vision/analyze",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_vehicles"] == 5
        assert data["congestion_level"] == 1
        assert "annotated_image_base64" in data


def test_vision_analyze_invalid_file(client, mock_predictor):
    """Test /api/v1/vision/analyze with non-image file."""
    test_client, _ = client
    
    resp = test_client.post(
        "/api/v1/vision/analyze",
        files={"file": ("test.txt", b"not an image", "text/plain")}
    )
    assert resp.status_code == 400


def test_vision_analyze_empty_file(client, mock_predictor):
    """Test /api/v1/vision/analyze with empty file."""
    test_client, _ = client
    
    resp = test_client.post(
        "/api/v1/vision/analyze",
        files={"file": ("empty.jpg", b"", "image/jpeg")}
    )
    assert resp.status_code == 400


# ─────────────────────────────────────────────────────────────
# Additional endpoint tests
# ─────────────────────────────────────────────────────────────

def test_segments_endpoint(client, mock_predictor):
    """Test /api/v1/segments with mocked DB."""
    test_client, mock_db = client
    
    mock_rows = [
        {"segment_id": "Q1_NTH_001", "street_name": "Nguyễn Thái Học", "district_code": "Q1",
         "lat_start": 10.78, "lon_start": 106.70, "lat_end": 10.79, "lon_end": 106.71,
         "lanes": 4, "length_m": 500},
        {"segment_id": "Q3_CMT_002", "street_name": "Cách Mạng Tháng 8", "district_code": "Q3",
         "lat_start": 10.78, "lon_start": 106.68, "lat_end": 10.79, "lon_end": 106.69,
         "lanes": 6, "length_m": 1200},
    ]
    mock_db.execute.return_value = make_mock_result(mock_rows)
    
    resp = test_client.get("/api/v1/segments")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    assert len(data["segments"]) == 2


def test_districts_endpoint(client, mock_predictor):
    """Test /api/v1/districts with mocked DB."""
    test_client, mock_db = client
    
    mock_rows = [
        {"code": "Q1", "name": "Quận 1"},
        {"code": "Q3", "name": "Quận 3"},
    ]
    mock_db.execute.return_value = make_mock_result(mock_rows)
    
    resp = test_client.get("/api/v1/districts")
    assert resp.status_code == 200
    data = resp.json()
    assert "districts" in data
    assert len(data["districts"]) == 2


# ─────────────────────────────────────────────────────────────
# /api/v1/history and /api/v1/stats/hourly tests
# ─────────────────────────────────────────────────────────────

def test_history_endpoint(client, mock_predictor):
    """Test /api/v1/history/{segment_id} with mocked DB."""
    test_client, mock_db = client
    
    mock_rows = [
        {"recorded_at": "2026-01-15T08:00:00", "hour": 8, "avg_speed_kmh": 45.0,
         "vehicle_count": 300, "congestion_level": 1, "weather_condition": "clear"},
        {"recorded_at": "2026-01-15T07:30:00", "hour": 7, "avg_speed_kmh": 35.0,
         "vehicle_count": 450, "congestion_level": 2, "weather_condition": "rain"},
    ]
    mock_db.execute.return_value = make_mock_result(mock_rows)
    
    resp = test_client.get("/api/v1/history/Q1_NTH_001?hours=24")
    assert resp.status_code == 200
    data = resp.json()
    assert data["segment_id"] == "Q1_NTH_001"
    assert data["hours_requested"] == 24
    assert len(data["records"]) == 2


def test_hourly_stats_endpoint(client, mock_predictor):
    """Test /api/v1/stats/hourly with mocked DB."""
    test_client, mock_db = client
    
    mock_rows = [
        {"hour": 7, "day_of_week": 1, "avg_congestion": 1.5, "avg_speed": 35.0, "record_count": 100},
        {"hour": 8, "day_of_week": 1, "avg_congestion": 2.0, "avg_speed": 25.0, "record_count": 120},
    ]
    mock_db.execute.return_value = make_mock_result(mock_rows)
    
    resp = test_client.get("/api/v1/stats/hourly")
    assert resp.status_code == 200
    data = resp.json()
    assert "stats" in data
    assert len(data["stats"]) == 2


def test_segment_detail_endpoint(client, mock_predictor):
    """Test /api/v1/segments/{segment_id} with mocked DB."""
    test_client, mock_db = client
    
    mock_rows = [{
        "segment_id": "Q1_NTH_001",
        "street_name": "Nguyễn Thái Học",
        "district_code": "Q1",
        "lat_start": 10.78,
        "lon_start": 106.70,
        "lat_end": 10.79,
        "lon_end": 106.71,
        "lanes": 4,
        "length_m": 500,
    }]
    mock_db.execute.return_value = make_mock_result(mock_rows)
    
    resp = test_client.get("/api/v1/segments/Q1_NTH_001")
    assert resp.status_code == 200
    data = resp.json()
    assert data["segment_id"] == "Q1_NTH_001"
    assert data["street_name"] == "Nguyễn Thái Học"


def test_segment_detail_not_found(client, mock_predictor):
    """Test /api/v1/segments/{segment_id} returns 404 for unknown segment."""
    test_client, mock_db = client
    
    mock_rows = []
    mock_db.execute.return_value = make_mock_result(mock_rows)
    
    resp = test_client.get("/api/v1/segments/UNKNOWN_000")
    assert resp.status_code == 404


if __name__ == "__main__":
    pytest.main([__file__, "-v"])