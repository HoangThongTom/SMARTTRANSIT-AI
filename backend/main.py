"""
SmartTransit AI — FastAPI Backend
REST API cho hệ thống dự báo kẹt xe TP.HCM
"""

import os
import json
from datetime import datetime, timedelta
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Query, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import text
from loguru import logger

from app.config import get_db, check_db_connection, MODEL_PATH
from app.Predictor import predictor, PredictionInput, PredictionOutput, PredictionInputBatch
from app.vision import analyze_image
from app.security import RateLimitMiddleware, verify_api_key

# ─────────────────────────────────────────────────────────────
# LIFESPAN (startup / shutdown)
# ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Chạy khi server start và shutdown."""
    logger.info("🚀 SmartTransit API đang khởi động...")

    # Kiểm tra DB
    if not check_db_connection():
        logger.warning("⚠️  Database chưa kết nối được — một số endpoint sẽ không hoạt động")

    # Load ALL AI models
    metrics_path = MODEL_PATH.replace("traffic_model.joblib", "metrics.json")
    try:
        predictor.load_all(metrics_path)
        logger.success("✅ All AI Models loaded thành công")
    except FileNotFoundError as e:
        logger.warning(f"⚠️  {e} — Hãy chạy train_pipeline.py trước")

    logger.success("✅ SmartTransit API sẵn sàng!")
    yield
    logger.info("👋 API đang tắt...")


# ─────────────────────────────────────────────────────────────
# APP INSTANCE
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="SmartTransit AI",
    description="🚌 API dự báo ùn tắc giao thông TP.HCM bằng Machine Learning và Thị giác máy tính",
    version="1.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate limiting middleware (applies to all endpoints except excluded paths)
app.add_middleware(RateLimitMiddleware)


# ─────────────────────────────────────────────────────────────
# ROOT & HEALTH
# ─────────────────────────────────────────────────────────────
@app.get("/", tags=["System"])
def root():
    return {
        "name": "SmartTransit AI API",
        "version": "1.1.0",
        "status": "running",
        "docs": "/docs",
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "model_loaded": predictor.is_loaded,
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/v1/model-info", tags=["System"])
def model_info():
    """Thông tin về AI model đang chạy."""
    return predictor.model_info


# ─────────────────────────────────────────────────────────────
# ROAD SEGMENTS
# ─────────────────────────────────────────────────────────────
@app.get("/api/v1/segments", tags=["Roads"])
def get_segments(
    district: Optional[str] = Query(None, description="Lọc theo quận: Q1, Q3, BT..."),
    db: Session = Depends(get_db)
):
    """Danh sách tất cả đoạn đường."""
    query = text("""
        SELECT rs.*, d.name as district_name
        FROM road_segments rs
        JOIN districts d ON rs.district_code = d.code
        WHERE (:district IS NULL OR rs.district_code = :district)
        ORDER BY rs.district_code, rs.street_name
    """)
    result = db.execute(query, {"district": district}).mappings().all()
    return {"count": len(result), "segments": [dict(r) for r in result]}


@app.get("/api/v1/segments/{segment_id}", tags=["Roads"])
def get_segment(segment_id: str, db: Session = Depends(get_db)):
    """Chi tiết một đoạn đường."""
    result = db.execute(
        text("SELECT * FROM road_segments WHERE segment_id = :sid"),
        {"sid": segment_id}
    ).mappings().first()
    if not result:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy segment: {segment_id}")
    return dict(result)


# ─────────────────────────────────────────────────────────────
# REAL-TIME TRAFFIC
# ─────────────────────────────────────────────────────────────
@app.get("/api/v1/realtime", tags=["Traffic"])
def get_realtime_traffic(
    district: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Trạng thái giao thông hiện tại (từ view current_traffic_status)."""
    query = """
        SELECT *
        FROM current_traffic_status
        WHERE (:district IS NULL OR district_code = :district)
        ORDER BY congestion_level DESC, district_code
    """
    result = db.execute(text(query), {"district": district}).mappings().all()
    data = [dict(r) for r in result]

    # Đếm theo mức độ
    summary = {0: 0, 1: 0, 2: 0, 3: 0}
    for row in data:
        lvl = row.get("congestion_level") or 0
        summary[lvl] = summary.get(lvl, 0) + 1

    return {
        "timestamp": datetime.now().isoformat(),
        "total_segments": len(data),
        "summary": {
            "thong_thoang": summary[0],
            "cham": summary[1],
            "ket_nhe": summary[2],
            "ket_nang": summary[3],
        },
        "segments": data,
    }


@app.get("/api/v1/hotspots", tags=["Traffic"])
def get_hotspots(
    limit: int = Query(10, ge=1, le=50),
    db: Session = Depends(get_db)
):
    """Top N đoạn đường kẹt xe nặng nhất."""
    query = text("""
        SELECT segment_id, street_name, district_code,
               congestion_level, avg_speed_kmh, status_label, status_color,
               lat_start, lon_start, lat_end, lon_end
        FROM current_traffic_status
        ORDER BY congestion_level DESC, avg_speed_kmh ASC
        LIMIT :limit
    """)
    result = db.execute(query, {"limit": limit}).mappings().all()
    return {"hotspots": [dict(r) for r in result]}


# ─────────────────────────────────────────────────────────────
# HISTORICAL DATA
# ─────────────────────────────────────────────────────────────
@app.get("/api/v1/history/{segment_id}", tags=["Traffic"])
def get_history(
    segment_id: str,
    hours: int = Query(24, ge=1, le=168, description="Số giờ lịch sử cần lấy"),
    db: Session = Depends(get_db)
):
    """Lịch sử giao thông của một đoạn đường."""
    query = text("""
        SELECT recorded_at, hour, avg_speed_kmh, vehicle_count,
               congestion_level, weather_condition
        FROM traffic_records
        WHERE segment_id = :sid
          AND recorded_at >= NOW() - INTERVAL '1 hour' * :hours
        ORDER BY recorded_at DESC
        LIMIT 200
    """)
    result = db.execute(query, {"sid": segment_id, "hours": hours}).mappings().all()
    return {
        "segment_id": segment_id,
        "hours_requested": hours,
        "records": [dict(r) for r in result]
    }


@app.get("/api/v1/stats/hourly", tags=["Analytics"])
def get_hourly_stats(
    day_of_week: Optional[int] = Query(None, ge=0, le=6),
    db: Session = Depends(get_db)
):
    """Thống kê kẹt xe theo giờ trong ngày."""
    query = text("""
        SELECT hour, day_of_week, avg_congestion, avg_speed, record_count
        FROM hourly_congestion_stats
        WHERE (:dow IS NULL OR day_of_week = :dow)
        ORDER BY day_of_week, hour
    """)
    result = db.execute(query, {"dow": day_of_week}).mappings().all()
    return {"stats": [dict(r) for r in result]}


# ─────────────────────────────────────────────────────────────
# AI PREDICTION HELPERS
# ─────────────────────────────────────────────────────────────
def _fetch_speed_lags(db: Session, segment_id: str) -> dict:
    """
    Lấy tốc độ lịch sử từ DB cho model (dữ liệu 30 phút/bản ghi):
    - speed_lag1h     : 2 bản ghi trước (~1 giờ)
    - speed_lag24h    : 48 bản ghi trước (~24 giờ)
    - speed_rolling3h : trung bình 6 bản ghi gần nhất (~3 giờ)
    """
    try:
        rows = db.execute(text("""
            SELECT avg_speed_kmh
            FROM traffic_records
            WHERE segment_id = :sid AND avg_speed_kmh IS NOT NULL
              AND recorded_at <= NOW()
            ORDER BY recorded_at DESC
            LIMIT 49
        """), {"sid": segment_id}).scalars().all()
    except Exception as e:
        logger.warning(f"Không lấy được lịch sử tốc độ cho {segment_id}: {e}")
        return {}

    if not rows:
        return {}

    speeds = [float(v) for v in rows]
    latest = speeds[0]
    return {
        "speed_lag1h": speeds[2] if len(speeds) > 2 else latest,
        "speed_lag24h": speeds[48] if len(speeds) > 48 else latest,
        "speed_rolling3h": sum(speeds[:6]) / len(speeds[:6]),
    }


def _fill_lags(inp: PredictionInput, lags: dict) -> PredictionInput:
    """Điền các giá trị lag còn trống từ lịch sử DB."""
    data = inp.model_dump()
    for key in ("speed_lag1h", "speed_lag24h", "speed_rolling3h"):
        if data[key] is None and key in lags:
            data[key] = lags[key]
    return PredictionInput(**data)


def _save_prediction(db: Session, inp: PredictionInput, result: PredictionOutput):
    """Ghi kết quả dự báo vào bảng predictions. Lỗi DB không làm hỏng kết quả trả về."""
    try:
        now = datetime.now()
        target = now.replace(hour=inp.hour, minute=0, second=0, microsecond=0)
        if target < now:
            target += timedelta(days=1)
        db.execute(text("""
            INSERT INTO predictions
                (segment_id, target_datetime, predicted_level, confidence_score,
                 model_version, input_features)
            VALUES (:sid, :target, :level, :conf, 'v1.1', CAST(:features AS JSONB))
        """), {
            "sid": inp.segment_id,
            "target": target,
            "level": result.congestion_level,
            "conf": result.confidence,
            "features": json.dumps(inp.model_dump(), ensure_ascii=False, default=str),
        })
        db.commit()
    except Exception as e:
        db.rollback()
        logger.warning(f"Không lưu được prediction: {e}")


# ─────────────────────────────────────────────────────────────
# AI PREDICTION
# ─────────────────────────────────────────────────────────────
@app.post("/api/v1/predict", response_model=PredictionOutput, tags=["AI Prediction"])
def predict_congestion(inp: PredictionInput, db: Session = Depends(get_db)):
    """
    Dự báo mức độ kẹt xe cho một đoạn đường.

    - **segment_id**: Mã đoạn đường (VD: Q1_NTH_001)
    - **hour**: Giờ cần dự báo (0-23)
    - **day_of_week**: Ngày trong tuần (0=Thứ 2, 6=Chủ nhật)
    - **weather_condition**: Thời tiết (clear/rain/heavy_rain/fog)
    - **model_name**: (Optional) Model dùng dự báo: "best", "rf", "xgb", "lgbm", "lstm"
    - Các trường `speed_lag*` để trống sẽ được tự lấy từ lịch sử DB.
    """
    if not predictor.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="AI Model chưa sẵn sàng. Vui lòng train model trước: python ai_core/src/train_pipeline.py"
        )
    try:
        if any(v is None for v in (inp.speed_lag1h, inp.speed_lag24h, inp.speed_rolling3h)):
            inp = _fill_lags(inp, _fetch_speed_lags(db, inp.segment_id))
        result = predictor.predict(inp, db)
        _save_prediction(db, inp, result)
        return result
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/predict/batch", tags=["AI Prediction"])
def predict_batch(batch_input: PredictionInputBatch, db: Session = Depends(get_db)):
    """Dự báo nhiều đoạn đường cùng lúc (tối đa 50)."""
    if len(batch_input.inputs) > 50:
        raise HTTPException(status_code=400, detail="Tối đa 50 segments mỗi batch")
    if not predictor.is_loaded:
        raise HTTPException(status_code=503, detail="AI Model chưa sẵn sàng")

    lag_cache = {}
    results = []
    for inp in batch_input.inputs:
        try:
            if any(v is None for v in (inp.speed_lag1h, inp.speed_lag24h, inp.speed_rolling3h)):
                if inp.segment_id not in lag_cache:
                    lag_cache[inp.segment_id] = _fetch_speed_lags(db, inp.segment_id)
                inp = _fill_lags(inp, lag_cache[inp.segment_id])
            res = predictor.predict(inp, db)
            _save_prediction(db, inp, res)
            results.append(res.model_dump())
        except Exception as e:
            results.append({"segment_id": inp.segment_id, "error": str(e)})

    return {"count": len(results), "predictions": results, "model_used": predictor.current_model_display}


# ─────────────────────────────────────────────────────────────
# COMPUTER VISION (thử nghiệm)
# ─────────────────────────────────────────────────────────────
@app.post("/api/v1/vision/analyze", tags=["Computer Vision"])
async def vision_analyze(file: UploadFile = File(...)):
    """
    Phân tích ảnh camera giao thông bằng YOLO.
    Đếm xe theo loại, ước lượng mức kẹt và trả về ảnh đã vẽ khung.
    """
    data = await file.read()
    try:
        return analyze_image(data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Vision error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────
# DISTRICTS
# ─────────────────────────────────────────────────────────────
@app.get("/api/v1/districts", tags=["Roads"])
def get_districts(db: Session = Depends(get_db)):
    """Danh sách quận/huyện."""
    result = db.execute(text("SELECT * FROM districts ORDER BY code")).mappings().all()
    return {"districts": [dict(r) for r in result]}


# ─────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    from app.config import API_HOST, API_PORT
    uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=True)
