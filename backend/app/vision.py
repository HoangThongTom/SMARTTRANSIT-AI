"""
SmartTransit AI — Computer Vision (thử nghiệm)
Đếm phương tiện trong ảnh camera giao thông bằng YOLO và ước lượng mức kẹt.
"""

import base64
import threading
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from shared.features import CONGESTION_LABELS, CONGESTION_COLORS, SPEED_ESTIMATES

# Class id của COCO cho các loại phương tiện
VEHICLE_CLASSES = {
    2: ("car", "Ô tô"),
    3: ("motorcycle", "Xe máy"),
    5: ("bus", "Xe buýt"),
    7: ("truck", "Xe tải"),
}

# Màu khung theo loại xe (BGR cho OpenCV)
CLASS_COLORS = {
    2: (255, 170, 0),    # Ô tô — xanh dương
    3: (0, 200, 255),    # Xe máy — vàng
    5: (255, 0, 200),    # Xe buýt — tím
    7: (0, 100, 255),    # Xe tải — cam
}

# Hệ số quy đổi từ số xe trong 1 khung hình sang ước lượng xe / 30 phút
# (model được train với vehicle_count khoảng 50–1200 cho mỗi đoạn đường).
FRAME_TO_SEGMENT_FACTOR = 25
MAX_IMAGE_WIDTH = 1280
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

_model = None
_model_lock = threading.Lock()


def _get_model():
    """Load YOLO một lần duy nhất (lazy) để backend khởi động nhanh."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from ultralytics import YOLO

                weights = Path(__file__).resolve().parents[2] / "ai_core" / "models" / "yolov8n.pt"
                weights.parent.mkdir(parents=True, exist_ok=True)
                logger.info("📷 Đang load YOLO model...")
                _model = YOLO(str(weights))
                logger.success("✅ YOLO model loaded")
    return _model


def _estimate_level(total_vehicles: int, occupancy: float) -> int:
    """
    Ước lượng mức kẹt từ 1 khung hình.
    Kết hợp mật độ khung (tỷ lệ diện tích xe chiếm) và số xe đếm được.
    """
    score = 0.5 * min(1.0, total_vehicles / 30) + 0.5 * min(1.0, occupancy / 0.35)
    if score < 0.25:
        return 0
    if score < 0.5:
        return 1
    if score < 0.75:
        return 2
    return 3


def analyze_image(image_bytes: bytes, conf: float = 0.25) -> dict:
    """
    Phân tích 1 ảnh camera giao thông.
    Trả về số xe theo loại, mức kẹt ước lượng và ảnh đã vẽ khung (base64).
    """
    if not image_bytes:
        raise ValueError("Ảnh rỗng")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Ảnh quá lớn (tối đa 10 MB)")

    buf = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Không đọc được ảnh. Hãy dùng file JPG hoặc PNG.")

    # Thu nhỏ ảnh lớn để chạy nhanh hơn trên CPU
    h, w = img.shape[:2]
    if w > MAX_IMAGE_WIDTH:
        scale = MAX_IMAGE_WIDTH / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
        h, w = img.shape[:2]

    model = _get_model()
    results = model.predict(
        img,
        conf=conf,
        classes=list(VEHICLE_CLASSES.keys()),
        imgsz=640,
        verbose=False,
    )

    counts = {name: 0 for name, _ in VEHICLE_CLASSES.values()}
    box_area = 0.0
    overlay = img.copy()

    boxes = results[0].boxes if results else None
    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0])
            if cls_id not in VEHICLE_CLASSES:
                continue
            name, _ = VEHICLE_CLASSES[cls_id]
            counts[name] += 1
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            box_area += max(0, x2 - x1) * max(0, y2 - y1)
            color = CLASS_COLORS[cls_id]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            label = f"{name} {float(box.conf[0]):.2f}"
            cv2.putText(
                overlay, label, (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA
            )
            cv2.putText(
                overlay, label, (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
            )

    total = sum(counts.values())
    occupancy = min(1.0, box_area / float(w * h)) if w * h else 0.0
    level = _estimate_level(total, occupancy)
    est_vehicles = int(min(1200, max(50, total * FRAME_TO_SEGMENT_FACTOR)))
    speed_min, speed_max = SPEED_ESTIMATES[level]

    ok, jpg = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    annotated_b64 = base64.b64encode(jpg.tobytes()).decode() if ok else ""

    return {
        "total_vehicles": total,
        "counts": counts,
        "vehicle_density": round(occupancy, 3),
        "congestion_level": level,
        "congestion_label": CONGESTION_LABELS[level],
        "congestion_color": CONGESTION_COLORS[level],
        "speed_range_kmh": [speed_min, speed_max],
        "estimated_vehicle_count": est_vehicles,
        "image_width": w,
        "image_height": h,
        "annotated_image_base64": annotated_b64,
        "note": (
            f"Số xe trong 1 khung hình được quy đổi x{FRAME_TO_SEGMENT_FACTOR} "
            "thành ước lượng xe/30 phút để đưa vào model dự báo."
        ),
    }
