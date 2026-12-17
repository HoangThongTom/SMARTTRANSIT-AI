"""
SmartTransit AI — Định nghĩa feature và nhãn dùng chung.
Mọi nơi (train, xử lý dữ liệu, dự báo) đều đọc từ đây để không lệch thứ tự cột.
"""

# Thứ tự cột phải khớp tuyệt đối giữa lúc train và lúc dự báo.
FEATURE_COLS = [
    "hour", "day_of_week", "month",
    "is_holiday", "is_weekend", "is_rush_hour",
    "weather_encoded", "vehicle_count",
    "hour_sin", "hour_cos",          # Cyclic encoding cho giờ
    "dow_sin", "dow_cos",            # Cyclic encoding cho ngày
    "month_sin", "month_cos",        # Cyclic encoding cho tháng
    "speed_lag1h", "speed_lag24h",   # Lag features
    "speed_rolling3h",               # Rolling average
    "lanes",
]

TARGET_COL = "congestion_level"

WEATHER_MAP = {"clear": 0, "fog": 1, "rain": 2, "heavy_rain": 3}

CONGESTION_LABELS = {
    0: "Thông thoáng",
    1: "Chậm",
    2: "Kẹt nhẹ",
    3: "Kẹt nặng",
}

CONGESTION_COLORS = {
    0: "#27ae60",   # Xanh lá
    1: "#f39c12",   # Vàng
    2: "#e67e22",   # Cam
    3: "#c0392b",   # Đỏ
}

SPEED_ESTIMATES = {
    0: (45, 70),    # Thông thoáng
    1: (20, 45),    # Chậm
    2: (8, 20),     # Kẹt nhẹ
    3: (2, 8),      # Kẹt nặng
}
