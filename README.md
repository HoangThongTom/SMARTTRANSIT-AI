# 🚌 SmartTransit AI — Dự báo Kẹt xe TP.HCM bằng Machine Learning

> **Personal project** — Hệ thống end-to-end dự báo mức độ ùn tắc giao thông TP.HCM theo bối cảnh thời gian, thời tiết và lịch sử vận tốc.

[![Python](https://img.shields.io/badge/Python-3.11-blue)]()
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)]()
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B)]()
[![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-F7931E)]()
[![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED)]()

---

## 📖 Giới thiệu

Kẹt xe là vấn đề lớn ở TP.HCM, đặc biệt vào giờ cao điểm và khi trời mưa. Mình xây dựng **SmartTransit AI** — một hệ thống hoàn chỉnh từ dữ liệu → model AI → API → giao diện web — để:

- Phân tích dữ liệu giao thông theo giờ, ngày, thời tiết và ngày lễ.
- Dự báo mức độ kẹt xe của từng đoạn đường bằng học máy.
- Hiển thị bản đồ, biểu đồ và kết quả dự báo trên web dashboard.

> ⚠️ **Lưu ý:** Dữ liệu trong project là dữ liệu **mô phỏng** (mock data) có tọa độ thật của các tuyến đường TP.HCM, dùng cho mục đích học tập và demo. Dữ liệu `/api/v1/realtime` là ảnh chụp tại thời điểm chạy seeder, không phải dữ liệu live.

---

## ✨ Điểm nổi bật

- **End-to-end**: database, pipeline dữ liệu, model, REST API, dashboard và Docker đều nằm trong một repo.
- **Tránh data leakage**: model không dùng tốc độ hiện tại để đoán nhãn, chỉ dùng bối cảnh và tốc độ quá khứ (lag features).
- **Chia train/test theo thời gian**: 80% train, 20% test gần nhất, không chia random để tránh rò rỉ tương lai.
- **Một nguồn định nghĩa feature**: `shared/features.py` dùng chung cho lúc train và lúc dự báo, tránh lệch thứ tự cột.
- **Lưu lịch sử dự báo**: mỗi lần gọi `/api/v1/predict` được ghi vào bảng `predictions`.
- **Có test và notebook**: pytest cho predictor/API, notebook EDA và feature importance.

---

## 🏗️ Kiến trúc hệ thống

```
Người dùng
   │
   ▼
Streamlit Dashboard (frontend/)
   │  gọi REST API
   ▼
FastAPI Backend (backend/)  ──►  AI Model (Random Forest, .joblib)
   │                                 ▲
   ▼                                 │
PostgreSQL (database/)  ──►  AI Core (ai_core/): xử lý dữ liệu + train model
```

### Cấu trúc thư mục

```
smarttransit-ai/
├── database/         # schema.sql + mock_data.py (sinh dữ liệu mô phỏng TP.HCM)
├── ai_core/          # xử lý dữ liệu, train model, notebooks EDA
│   ├── src/          # data_processing.py, train_pipeline.py
│   ├── notebooks/    # 01_EDA_traffic.ipynb, 02_feature_importance.ipynb
│   └── models/       # model + metrics sau khi train (không commit)
├── backend/          # FastAPI REST API + Predictor
├── frontend/         # Streamlit dashboard (Folium, Plotly)
├── shared/           # Khai báo feature/nhãn dùng chung cho train và dự báo
├── tests/            # Test cơ bản bằng pytest
├── docker-compose.yml
├── requirements.txt
└── Makefile          # Lệnh nhanh khi phát triển
```

---

## 🛠️ Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Database | PostgreSQL 15 |
| Xử lý dữ liệu | Pandas, NumPy, SQLAlchemy |
| Machine Learning | Scikit-learn (Random Forest Classifier), Joblib |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit, Folium, Plotly |
| Triển khai | Docker, Docker Compose |
| Test | Pytest |

---

## 🚀 Hướng dẫn cài đặt và chạy

### Cách 1: Chạy nhanh bằng Docker (khuyến nghị)

```bash
# 1. Clone project
git clone <repo-url>
cd smarttransit-ai

# 2. Tạo file cấu hình môi trường
cp .env.example .env

# 3. Build và chạy toàn bộ hệ thống
#    (tự động chạy seeder để tạo dữ liệu, rồi trainer để train model)
docker-compose up --build -d

# 4. Kiểm tra các service
docker-compose ps
```

Sau khi chạy xong:

| Service | Địa chỉ |
|---|---|
| Web Dashboard | http://localhost:8501 |
| Backend API | http://localhost:8000 |
| API Docs (Swagger) | http://localhost:8000/docs |
| PostgreSQL | `localhost:5432` (đổi được qua `POSTGRES_PORT` trong `.env` nếu trùng cổng) |

### Cách 2: Chạy thủ công để phát triển

```bash
# 1. Cài thư viện
pip install -r requirements.txt

# 2. Chạy database và sinh dữ liệu (~172,800 bản ghi trong 6 tháng)
docker-compose up -d db
docker-compose up seeder

# 3. Xử lý dữ liệu và train model
docker-compose up trainer

# 4. Chạy backend (từ thư mục gốc project)
#    PowerShell (Windows):
$env:PYTHONPATH="backend"; python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
#    Git Bash / Linux / macOS:
PYTHONPATH=backend python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# 5. Chạy giao diện
cd frontend
streamlit run app.py
```

### Lệnh nhanh với Makefile

```bash
make install    # cài thư viện
make up         # chạy toàn bộ bằng Docker
make seed       # sinh dữ liệu
make train      # train model
make backend    # chạy API
make frontend   # chạy dashboard
make test       # chạy test
```

---

## 📊 Dữ liệu

Dữ liệu mô phỏng được sinh bởi `database/mock_data.py`:

- **8 quận**: Quận 1, Quận 3, Quận 5, Bình Thạnh, Tân Bình, Gò Vấp, Phú Nhuận, Thủ Đức.
- **20 đoạn đường** có tọa độ GPS thật.
- **6 tháng lịch sử**, mỗi đoạn đường có 1 bản ghi mỗi 30 phút (~172,800 bản ghi).
- Mẫu kẹt xe theo giờ cao điểm (7–8h sáng, 17–18h chiều), cuối tuần thấp hơn ngày thường, tăng khi mưa.
- Các bảng chính: `districts`, `road_segments`, `traffic_records`, `predictions`, `special_events`.
- View thống kê: `current_traffic_status`, `hourly_congestion_stats`.

---

## 🤖 Model AI

### Bài toán

Phân loại đa lớp cho từng đoạn đường tại một thời điểm:

| Nhãn | Ý nghĩa | Màu |
|---|---|---|
| `0` | Thông thoáng | 🟢 Xanh lá |
| `1` | Chậm | 🟡 Vàng |
| `2` | Kẹt nhẹ | 🟠 Cam |
| `3` | Kẹt nặng | 🔴 Đỏ |

### Thuật toán

- **Random Forest Classifier** (Scikit-learn), huấn luyện trên dữ liệu đã chia **80% train / 20% test theo thời gian**.
- Các tham số: `n_estimators=200`, `max_depth=20`, `class_weight="balanced"`.
- Hỗ trợ dò tham số bằng `GridSearchCV` khi chạy `train_pipeline.run(tune=True)`.
- Danh sách feature được khai báo **một lần duy nhất** trong `shared/features.py`, dùng chung cho lúc train và lúc dự báo.

### Đặc trưng đầu vào (18 đặc trưng)

- **Thời gian dạng chu kỳ**: `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `month_sin`, `month_cos` (tránh đứt gãy 23h → 0h).
- **Bối cảnh đô thị**: `is_holiday`, `is_weekend`, `is_rush_hour`, `weather_encoded`, `lanes`, `vehicle_count`.
- **Tốc độ quá khứ**: `speed_lag1h` (1 giờ trước), `speed_lag24h` (24 giờ trước), `speed_rolling3h` (trung bình 3 giờ qua).
- **Thời gian**: `hour`, `day_of_week`, `month`.

Model **không** dùng tốc độ hiện tại làm đầu vào để tránh rò rỉ dữ liệu. Khi dự báo, backend lấy tốc độ quá khứ từ bảng `traffic_records`.

### Đánh giá

Sau khi train, kết quả được lưu trong `ai_core/models/metrics.json`:

- Accuracy, F1 weighted, F1 macro.
- Confusion matrix.
- Cross-validation 5-fold (mean ± std).
- Top 10 đặc trưng quan trọng nhất.

```bash
# Xem nhanh kết quả
cat ai_core/models/metrics.json
# hoặc
curl http://localhost:8000/api/v1/model-info
```

---

## 📡 API endpoints

| Method | Endpoint | Mô tả |
|---|---|---|
| GET | `/` | Thông tin hệ thống |
| GET | `/health` | Kiểm tra trạng thái API và model |
| GET | `/api/v1/model-info` | Thông tin model và metrics |
| GET | `/api/v1/segments` | Danh sách đoạn đường (lọc `?district=Q1`) |
| GET | `/api/v1/segments/{segment_id}` | Chi tiết một đoạn đường |
| GET | `/api/v1/districts` | Danh sách quận/huyện |
| GET | `/api/v1/realtime` | Trạng thái giao thông hiện tại (lọc `?district=Q1`) |
| GET | `/api/v1/hotspots?limit=10` | Top điểm kẹt xe nặng nhất |
| GET | `/api/v1/history/{segment_id}?hours=24` | Lịch sử giao thông của một đoạn đường |
| GET | `/api/v1/stats/hourly?day_of_week=2` | Thống kê kẹt xe theo giờ |
| POST | `/api/v1/predict` | Dự báo một đoạn đường |
| POST | `/api/v1/predict/batch` | Dự báo nhiều đoạn đường (tối đa 50) |

### Ví dụ gọi dự báo

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "segment_id": "Q1_NTH_001",
    "hour": 17,
    "day_of_week": 2,
    "month": 6,
    "is_holiday": false,
    "weather_condition": "rain",
    "lanes": 4
  }'
```

Input:

```json
{
  "segment_id": "Q1_NTH_001",
  "hour": 17,
  "day_of_week": 2,
  "month": 6,
  "is_holiday": false,
  "weather_condition": "rain",
  "vehicle_count": null,
  "lanes": 4,
  "speed_lag1h": null,
  "speed_lag24h": null,
  "speed_rolling3h": null
}
```

- `weather_condition`: `clear`, `rain`, `heavy_rain`, `fog`.
- `day_of_week`: `0` = Thứ 2 … `6` = Chủ nhật.
- Ba trường `speed_lag*` có thể bỏ trống, backend sẽ tự lấy từ lịch sử theo `segment_id`.

Output rút gọn:

```json
{
  "segment_id": "Q1_NTH_001",
  "congestion_level": 3,
  "congestion_label": "Kẹt nặng",
  "congestion_color": "#c0392b",
  "confidence": 0.91,
  "probabilities": {
    "Thông thoáng": 0.02,
    "Chậm": 0.02,
    "Kẹt nhẹ": 0.05,
    "Kẹt nặng": 0.91
  },
  "estimated_speed_kmh": 5.0,
  "recommendation": "🔴 Kẹt xe nặng! Nên đổi tuyến đường hoặc chờ thêm 30-60 phút."
}
```

Mỗi lần gọi `/predict` đều được ghi vào bảng `predictions` để xem lại lịch sử dự báo.

---

## 🖥️ Tính năng dashboard

- **🗺️ Bản đồ thời gian thực** — bản đồ Folium hiển thị 20 đoạn đường theo màu mức kẹt, lọc theo quận.
- **📊 Phân tích thống kê** — biểu đồ mức kẹt và tốc độ theo giờ, heatmap cả tuần.
- **🤖 Dự báo AI** — chọn đoạn đường, giờ, thời tiết, ngày lễ rồi bấm dự báo; hiển thị nhãn, độ tin cậy, xác suất từng mức và khuyến nghị.
- **📍 Điểm kẹt xe** — bản đồ và bảng xếp hạng các đoạn đường kẹt nặng nhất.

---

## 📓 Notebooks EDA

```bash
jupyter notebook ai_core/notebooks/
```

| Notebook | Nội dung |
|---|---|
| `01_EDA_traffic.ipynb` | Phân phối mức kẹt, cao điểm theo giờ, ảnh hưởng thời tiết và cuối tuần |
| `02_feature_importance.ipynb` | Tầm quan trọng của các đặc trưng bằng Random Forest |

---

## ✅ Test

```bash
pytest tests -q
# hoặc
make test
```

- `tests/test_basic.py`: kiểm tra thứ tự feature, lag lấy từ lịch sử, fallback khi thiếu dữ liệu.
- `tests/test_api.py`: kiểm tra `/`, `/health`, `/api/v1/model-info`.

---

## 🧠 Bài học rút ra

- **Data leakage rất dễ xảy ra**: nếu lấy tốc độ hiện tại làm feature, model đạt điểm cao nhưng thực chất chỉ học lại nhãn. Cần tách rõ feature quá khứ và feature hiện tại.
- **Thứ tự feature phải thống nhất**: lúc train và lúc dự báo mà lệch cột thì model vẫn chạy nhưng kết quả sai. Vì vậy mình gom danh sách feature về một chỗ (`shared/features.py`).
- **Docker giúp tái lập môi trường**: cần chú ý build context và đường dẫn tương đối khi chạy trong container.
- **Đánh giá model cần công bằng**: chia dữ liệu theo thời gian giúp phản ánh đúng khả năng dự báo tương lai.

---

## ⚠️ Hạn chế

- Dữ liệu là **mô phỏng**, chưa lấy từ cảm biến hay API giao thông thật (Google Maps, TomTom...).
- Dữ liệu `/api/v1/realtime` chỉ là trạng thái cuối cùng lúc seed, không tự cập nhật theo thời gian thực.
- Số lượng đoạn đường còn ít (20 đoạn, 8 quận).
- Chưa có xác thực người dùng, phân quyền hay giới hạn tần suất gọi API.

## 🚀 Hướng phát triển

- Kết nối dữ liệu giao thông thật theo thời gian thực.
- Thử nghiệm thêm các model khác (XGBoost, LightGBM) và so sánh kết quả.
- Thêm tính năng tìm tuyến đường thay thế ít kẹt hơn.
- Ghi log dự báo, đánh giá sai số thực tế theo thời gian.
- Thêm xác thực API và deploy lên cloud.

---

## 👤 Tác giả

- **Họ tên:** _Điền tên_
- **GitHub:** _Điền link GitHub_
- **Email:** _Điền email_
- **LinkedIn:** _Điền link LinkedIn (nếu có)_

---

## 📄 Giấy phép

Dự án dùng cho mục đích học tập và portfolio cá nhân. Dữ liệu mô phỏng, không dùng cho mục đích thương mại.
