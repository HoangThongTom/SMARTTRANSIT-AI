"""
SmartTransit AI — Test cơ bản cho API (không cần model hay dữ liệu).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402


def test_root_and_health():
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.json()["status"] == "running"

        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "model_loaded" in data


def test_model_info_lists_features():
    with TestClient(app) as client:
        resp = client.get("/api/v1/model-info")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data["loaded"], bool)
        assert "vehicle_count" in data["feature_names"]
