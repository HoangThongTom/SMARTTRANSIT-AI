"""
SmartTransit AI — Sequence Data Preparation for LSTM/GRU
Tạo chuỗi cửa sổ trượt theo segment_id, chuẩn hóa bằng StandardScaler.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from shared.features import FEATURE_COLS, TARGET_COL  # noqa: E402

MODEL_DIR = ROOT / "ai_core" / "models"
SCALER_PATH = str(MODEL_DIR / "seq_scaler.joblib")

# ─────────────────────────────────────────────────────────────
# SEQUENCE GENERATION
# ─────────────────────────────────────────────────────────────
def create_sequences(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    seq_len: int = 12,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tạo chuỗi sliding window cho từng segment_id.
    
    Args:
        df: DataFrame đã có features, sort by segment_id, recorded_at
        feature_cols: Danh sách cột features (đúng thứ tự FEATURE_COLS)
        target_col: Tên cột target
        seq_len: Độ dài chuỗi (số bước thời gian, mỗi bước 30 phút)
        stride: Bước nhảy (1 = overlap tối đa)
    
    Returns:
        X: shape (N, seq_len, n_features)
        y: shape (N,) - nhãn tại bước cuối cùng của chuỗi
    """
    logger.info(f"🔄 Tạo sequences (seq_len={seq_len}, stride={stride})...")
    
    # Đảm bảo sort đúng thứ tự
    df = df.sort_values(["segment_id", "recorded_at"]).copy()
    
    sequences_X = []
    sequences_y = []
    
    for seg_id, group in df.groupby("segment_id"):
        group = group.reset_index(drop=True)
        n_samples = len(group)
        
        if n_samples <= seq_len:
            continue
        
        # Features và target
        X_seg = group[feature_cols].values.astype(np.float32)
        y_seg = group[target_col].values.astype(np.int64)
        
        # Sliding window
        for i in range(0, n_samples - seq_len, stride):
            # Input: seq_len bước, target: bước tiếp theo (i + seq_len)
            seq_X = X_seg[i:i + seq_len]
            seq_y = y_seg[i + seq_len]  # Predict t+1 based on t-seq_len+1 ... t
            
            sequences_X.append(seq_X)
            sequences_y.append(seq_y)
    
    X = np.array(sequences_X, dtype=np.float32)
    y = np.array(sequences_y, dtype=np.int64)
    
    logger.success(f"  ✅ Tạo được {len(X):,} sequences, shape X={X.shape}, y={y.shape}")
    return X, y


def split_sequences_by_time(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2):
    """Chia train/test theo thời gian (test là phần cuối)."""
    n = len(X)
    split_idx = int(n * (1 - test_ratio))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    logger.success(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")
    return X_train, y_train, X_test, y_test


def fit_scaler(X_train: np.ndarray) -> StandardScaler:
    """
    Fit StandardScaler trên tập train.
    X_train shape: (N, seq_len, n_features)
    """
    logger.info("📏 Fit StandardScaler trên train data...")
    n_samples, seq_len, n_features = X_train.shape
    # Reshape để fit scaler: (N * seq_len, n_features)
    X_flat = X_train.reshape(-1, n_features)
    scaler = StandardScaler()
    scaler.fit(X_flat)
    logger.success(f"  ✅ Scaler fitted: mean={scaler.mean_[:3]}..., scale={scaler.scale_[:3]}...")
    return scaler


def transform_sequences(X: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Áp dụng scaler lên sequences."""
    n_samples, seq_len, n_features = X.shape
    X_flat = X.reshape(-1, n_features)
    X_scaled = scaler.transform(X_flat)
    return X_scaled.reshape(n_samples, seq_len, n_features).astype(np.float32)


def save_scaler(scaler: StandardScaler, path: str = SCALER_PATH):
    """Lưu scaler ra file."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)
    logger.success(f"  ✅ Saved scaler: {Path(path).name}")


def load_scaler(path: str = SCALER_PATH) -> StandardScaler:
    """Load scaler từ file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Scaler không tìm thấy: {path}")
    return joblib.load(path)


# ─────────────────────────────────────────────────────────────
# FULL PIPELINE
# ─────────────────────────────────────────────────────────────
def run_sequence_pipeline(seq_len: int = 12, stride: int = 1, test_ratio: float = 0.2):
    """
    Pipeline đầy đủ: load data → create sequences → split → fit scaler → transform → save.
    """
    from ai_core.src.data_processing import load_raw_data, clean_data, engineer_features, time_based_split
    from sqlalchemy import create_engine
    
    DATABASE_URL = os.getenv(
        "DATABASE_URL",
        "postgresql://smartuser:smartpass123@localhost:5432/smarttransit"
    )
    
    logger.info("=" * 55)
    logger.info("  SmartTransit AI — Sequence Data Pipeline (LSTM)")
    logger.info("=" * 55)
    
    # Load và process data (giống train pipeline)
    engine = create_engine(DATABASE_URL)
    df_raw = load_raw_data(engine)
    df_clean = clean_data(df_raw)
    df_features = engineer_features(df_clean)
    
    # Tạo sequences TRƯỚC KHI split (để giữ thứ tự thời gian toàn cục)
    X, y = create_sequences(df_features, FEATURE_COLS, TARGET_COL, seq_len, stride)
    
    # Split theo thời gian
    X_train, y_train, X_test, y_test = split_sequences_by_time(X, y, test_ratio)
    
    # Fit scaler trên train
    scaler = fit_scaler(X_train)
    
    # Transform
    X_train_scaled = transform_sequences(X_train, scaler)
    X_test_scaled = transform_sequences(X_test, scaler)
    
    # Save scaler
    save_scaler(scaler)
    
    # Save numpy arrays (tùy chọn, để load nhanh)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.save(MODEL_DIR / "X_train_seq.npy", X_train_scaled)
    np.save(MODEL_DIR / "y_train_seq.npy", y_train)
    np.save(MODEL_DIR / "X_test_seq.npy", X_test_scaled)
    np.save(MODEL_DIR / "y_test_seq.npy", y_test)
    
    logger.success(f"  ✅ Saved sequences to {MODEL_DIR}")
    logger.success("✅ Sequence pipeline hoàn thành!")
    
    return X_train_scaled, y_train, X_test_scaled, y_test, scaler


if __name__ == "__main__":
    run_sequence_pipeline()