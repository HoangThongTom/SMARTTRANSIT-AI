"""
SmartTransit AI — TomTom Real-time Traffic Sync
Lấy tốc độ giao thông thực tế từ TomTom Traffic Flow API và ghi vào traffic_records.

Chạy 1 lần:    python database/sync_tomtom.py
Chạy liên tục: python database/sync_tomtom.py --loop --interval 2700
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv
from loguru import logger
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "database")):
    if p not in sys.path:
        sys.path.insert(0, p)
load_dotenv(ROOT / ".env")

from mock_data import build_holiday_dates, is_holiday  # noqa: E402

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://smartuser:smartpass123@localhost:5432/smarttransit",
)
TOMTOM_URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/{zoom}/json"
DEFAULT_INTERVAL = 2700  # 45 phút/lần (20 đoạn ≈ 640 request/ngày ≈ 19.200/tháng, vừa gói miễn phí 20.000/tháng)


# ─────────────────────────────────────────────────────────────
# XỬ LÝ DỮ LIỆU
# ─────────────────────────────────────────────────────────────
def level_from_flow(current_speed: float, free_flow_speed: float,
                    road_closure: bool = False) -> int:
    """Quy đổi tốc độ TomTom sang mức kẹt 0-3 theo tỉ lệ tốc độ hiện tại / lý tưởng."""
    if road_closure:
        return 3
    if not free_flow_speed:
        return 0
    ratio = current_speed / free_flow_speed
    if ratio < 0.40:
        return 3
    if ratio < 0.65:
        return 2
    if ratio < 0.85:
        return 1
    return 0


def _midpoint(seg: dict) -> tuple:
    """Điểm giữa đoạn đường (lat, lon), dùng làm điểm truy vấn TomTom."""
    lat = float(seg["lat_start"])
    lon = float(seg["lon_start"])
    if seg.get("lat_end") is not None and seg.get("lon_end") is not None:
        lat = (lat + float(seg["lat_end"])) / 2
        lon = (lon + float(seg["lon_end"])) / 2
    return lat, lon


def _redact(text: str, api_key: str) -> str:
    """Che mất API key trước khi ghi log."""
    return text.replace(api_key, "***") if api_key else text


def fetch_flow_segment(client: httpx.Client, api_key: str,
                       lat: float, lon: float, zoom: int = 18) -> dict:
    """Gọi TomTom Flow Segment Data, trả về dict flowSegmentData."""
    r = client.get(
        TOMTOM_URL.format(zoom=zoom),
        params={"key": api_key, "point": f"{lat:.6f},{lon:.6f}", "unit": "KMPH"},
    )
    r.raise_for_status()
    return r.json().get("flowSegmentData") or {}


# ─────────────────────────────────────────────────────────────
# ĐỒNG BỘ
# ─────────────────────────────────────────────────────────────
def sync_once(api_key: str, zoom: int = 18,
              client: httpx.Client | None = None) -> int:
    """Lấy dữ liệu cho tất cả đoạn đường và ghi 1 bản ghi/đoạn vào traffic_records."""
    engine = create_engine(DATABASE_URL)
    now = datetime.now().astimezone()
    holidays = build_holiday_dates(now.year, now.year + 1)
    records = []

    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=10)

    try:
        with Session(engine) as session:
            segments = session.execute(text("""
                SELECT segment_id, lat_start, lon_start, lat_end, lon_end
                FROM road_segments
                WHERE lat_start IS NOT NULL AND lon_start IS NOT NULL
                ORDER BY segment_id
            """)).mappings().all()

            for seg in segments:
                lat, lon = _midpoint(dict(seg))
                try:
                    flow = fetch_flow_segment(client, api_key, lat, lon, zoom)
                except Exception as e:
                    logger.warning(f"  ⚠️  {seg['segment_id']}: {_redact(str(e), api_key)}")
                    continue
                if flow.get("currentSpeed") is None:
                    logger.warning(f"  ⚠️  {seg['segment_id']}: không có dữ liệu tốc độ")
                    continue

                speed = float(flow["currentSpeed"])
                free = float(flow.get("freeFlowSpeed") or 0)
                records.append({
                    "segment_id": seg["segment_id"],
                    "recorded_at": now,
                    "hour": now.hour,
                    "day_of_week": now.weekday(),
                    "month": now.month,
                    "is_holiday": is_holiday(now, holidays),
                    "weather_condition": None,
                    "avg_speed_kmh": round(speed, 2),
                    "vehicle_count": None,
                    "congestion_level": level_from_flow(
                        speed, free, bool(flow.get("roadClosure"))
                    ),
                })

            if records:
                session.execute(text("""
                    INSERT INTO traffic_records
                        (segment_id, recorded_at, hour, day_of_week, month,
                         is_holiday, weather_condition, avg_speed_kmh, vehicle_count,
                         congestion_level)
                    VALUES (:segment_id, :recorded_at, :hour, :day_of_week, :month,
                            :is_holiday, :weather_condition, :avg_speed_kmh,
                            :vehicle_count, :congestion_level)
                """), records)
                session.commit()
    finally:
        if own_client:
            client.close()
        engine.dispose()

    return len(records)


def main():
    parser = argparse.ArgumentParser(
        description="Đồng bộ tốc độ giao thông thực tế từ TomTom vào PostgreSQL."
    )
    parser.add_argument("--loop", action="store_true", help="Chạy lặp lại liên tục")
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL,
                        help=f"Giây giữa 2 lần đồng bộ (mặc định {DEFAULT_INTERVAL})")
    parser.add_argument("--zoom", type=int, default=18, help="Zoom TomTom (mặc định 18)")
    args = parser.parse_args()

    api_key = os.getenv("TOMTOM_API_KEY", "").strip()
    if not api_key:
        logger.error("Thiếu TOMTOM_API_KEY. Thêm API key TomTom vào file .env rồi chạy lại.")
        sys.exit(1)

    while True:
        try:
            count = sync_once(api_key, args.zoom)
            logger.success(
                f"✅ Đã đồng bộ {count} đoạn đường lúc {datetime.now().strftime('%H:%M:%S')}"
            )
        except Exception as e:
            logger.error(f"❌ Lỗi đồng bộ: {e}")
        if not args.loop:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
