# 📓 Notebooks — SmartTransit AI EDA

Thư mục này chứa các Jupyter Notebook để phân tích dữ liệu giao thông TP.HCM.

## Hướng dẫn chạy

```bash
pip install -r requirements.txt
jupyter notebook ai_core/notebooks/
```

Chạy lần lượt: `docker-compose up -d db` → `docker-compose up seeder` → `python ai_core/src/data_processing.py` trước khi mở notebook.

## Danh sách notebooks

| File | Nội dung |
|------|----------|
| `01_EDA_traffic.ipynb` | Khám phá dữ liệu: phân phối mức kẹt, cao điểm theo giờ, ảnh hưởng thời tiết và cuối tuần |
| `02_feature_importance.ipynb` | Xem tầm quan trọng của các đặc trưng bằng Random Forest |
