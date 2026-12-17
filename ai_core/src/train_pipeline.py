"""
SmartTransit AI — Model Training Pipeline
Train, evaluate và lưu nhiều model: Random Forest, XGBoost, LightGBM.
Lưu model tốt nhất làm `traffic_model.joblib` và metrics so sánh vào `metrics.json`.
"""

import os
import sys
import json
import joblib
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Tuple

import pandas as pd
import numpy as np
from dotenv import load_dotenv
from loguru import logger

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score
)
from sklearn.model_selection import cross_val_score

# XGBoost & LightGBM
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    logger.warning("xgboost chưa cài đặt, bỏ qua XGBoost")

try:
    from lightgbm import LGBMClassifier
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False
    logger.warning("lightgbm chưa cài đặt, bỏ qua LightGBM")


# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from shared.features import FEATURE_COLS, TARGET_COL, CONGESTION_LABELS  # noqa: E402

MODEL_DIR    = ROOT / "ai_core" / "models"
TRAIN_PATH   = str(MODEL_DIR / "train_data.parquet")
TEST_PATH    = str(MODEL_DIR / "test_data.parquet")
BEST_MODEL_PATH = str(MODEL_DIR / "traffic_model.joblib")  # model tốt nhất
METRICS_PATH = str(MODEL_DIR / "metrics.json")

# Các model file riêng
RF_MODEL_PATH   = str(MODEL_DIR / "rf_model.joblib")
XGB_MODEL_PATH  = str(MODEL_DIR / "xgb_model.joblib")
LGBM_MODEL_PATH = str(MODEL_DIR / "lgbm_model.joblib")


# ─────────────────────────────────────────────────────────────
# BƯỚC 1: LOAD PROCESSED DATA
# ─────────────────────────────────────────────────────────────
def load_data():
    """Load dữ liệu train/test từ parquet và lọc đúng danh sách features."""
    if not os.path.exists(TRAIN_PATH) or not os.path.exists(TEST_PATH):
        raise FileNotFoundError("Không tìm thấy dữ liệu parquet. Hãy chạy data_processing.py trước.")

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)

    X_train = train_df[FEATURE_COLS]
    X_test = test_df[FEATURE_COLS]

    y_train = train_df[TARGET_COL].astype(int)
    y_test = test_df[TARGET_COL].astype(int)

    logger.success(f"  Train: {X_train.shape} | Test: {X_test.shape}")
    logger.info(f"  Features: {len(FEATURE_COLS)} cột")
    return X_train, y_train, X_test, y_test, FEATURE_COLS


# ─────────────────────────────────────────────────────────────
# TRAIN FUNCTIONS CHO TỪNG MODEL
# ─────────────────────────────────────────────────────────────
def train_random_forest(X_train, y_train):
    logger.info("🌳 Train Random Forest Classifier...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    logger.success("  ✅ Random Forest trained!")
    return rf


def train_xgboost(X_train, y_train):
    if not XGB_AVAILABLE:
        raise RuntimeError("XGBoost chưa được cài đặt")
    logger.info("🚀 Train XGBoost Classifier...")
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=42,
        tree_method="hist",
        verbosity=0,
    )
    xgb.fit(X_train, y_train)
    logger.success("  ✅ XGBoost trained!")
    return xgb


def train_lightgbm(X_train, y_train):
    if not LGBM_AVAILABLE:
        raise RuntimeError("LightGBM chưa được cài đặt")
    logger.info("💡 Train LightGBM Classifier...")
    lgbm = LGBMClassifier(
        n_estimators=300,
        max_depth=10,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=1.0,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
        verbosity=-1,
        force_col_wise=True,
    )
    lgbm.fit(X_train, y_train)
    logger.success("  ✅ LightGBM trained!")
    return lgbm


# ─────────────────────────────────────────────────────────────
# HYPERPARAMETER TUNING (optional)
# ─────────────────────────────────────────────────────────────
def tune_model(X_train, y_train, model_type="rf", quick=True):
    """
    Tune hyperparameters cho model chỉ định.
    model_type: 'rf', 'xgb', 'lgbm'
    """
    from sklearn.model_selection import GridSearchCV

    logger.info(f"🔧 Hyperparameter Tuning cho {model_type.upper()}...")

    if model_type == "rf":
        if quick:
            param_grid = {
                "n_estimators": [100, 200],
                "max_depth": [15, 20, None],
                "min_samples_leaf": [1, 2],
            }
        else:
            param_grid = {
                "n_estimators": [100, 200, 300],
                "max_depth": [10, 20, 30, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            }
        base_model = RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=42)

    elif model_type == "xgb" and XGB_AVAILABLE:
        if quick:
            param_grid = {
                "n_estimators": [100, 200],
                "max_depth": [6, 8, 10],
                "learning_rate": [0.05, 0.1],
            }
        else:
            param_grid = {
                "n_estimators": [200, 300, 400],
                "max_depth": [6, 8, 10, 12],
                "learning_rate": [0.03, 0.05, 0.1],
                "subsample": [0.8, 0.9],
                "colsample_bytree": [0.8, 0.9],
            }
        base_model = XGBClassifier(
            objective="multi:softprob", num_class=4, eval_metric="mlogloss",
            n_jobs=-1, random_state=42, tree_method="hist", verbosity=0
        )

    elif model_type == "lgbm" and LGBM_AVAILABLE:
        if quick:
            param_grid = {
                "n_estimators": [100, 200],
                "max_depth": [8, 10, -1],
                "learning_rate": [0.05, 0.1],
            }
        else:
            param_grid = {
                "n_estimators": [200, 300, 400],
                "max_depth": [8, 10, 12, -1],
                "learning_rate": [0.03, 0.05, 0.1],
                "num_leaves": [31, 63, 127],
                "subsample": [0.8, 0.9],
                "colsample_bytree": [0.8, 0.9],
            }
        base_model = LGBMClassifier(
            class_weight="balanced", n_jobs=-1, random_state=42,
            verbosity=-1, force_col_wise=True
        )
    else:
        logger.warning(f"Model {model_type} không khả dụng, bỏ qua tuning")
        return None

    grid_search = GridSearchCV(
        base_model, param_grid, cv=3, scoring="f1_weighted",
        n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)

    logger.success(f"  Best params: {grid_search.best_params_}")
    logger.success(f"  Best CV score: {grid_search.best_score_:.4f}")
    return grid_search.best_estimator_


# ─────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, feature_names, model_name: str):
    logger.info(f"📊 Đánh giá {model_name} trên tập Test...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1_w     = f1_score(y_test, y_pred, average="weighted")
    f1_macro = f1_score(y_test, y_pred, average="macro")

    logger.info(f"\n{'='*50}")
    logger.info(f"  Model          : {model_name}")
    logger.info(f"  Accuracy       : {accuracy:.4f} ({accuracy*100:.2f}%)")
    logger.info(f"  F1 (weighted)  : {f1_w:.4f}")
    logger.info(f"  F1 (macro)     : {f1_macro:.4f}")
    logger.info(f"\n{classification_report(y_test, y_pred, target_names=list(CONGESTION_LABELS.values()))}")

    # Feature importance (nếu có)
    feature_importance = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        feat_imp = sorted(zip(feature_names, importances), key=lambda x: -x[1])
        logger.info("  Top 10 features quan trọng nhất:")
        for name, imp in feat_imp[:10]:
            bar = "█" * int(imp * 100)
            logger.info(f"    {name:<25} {bar} ({imp:.4f})")
        feature_importance = {name: float(imp) for name, imp in feat_imp}
    elif hasattr(model, "get_booster"):  # XGBoost
        try:
            importance_dict = model.get_booster().get_score(importance_type="gain")
            feat_imp = sorted(importance_dict.items(), key=lambda x: -x[1])
            logger.info("  Top 10 features quan trọng nhất (XGBoost gain):")
            for name, imp in feat_imp[:10]:
                bar = "█" * int(imp * 10)
                logger.info(f"    {name:<25} {bar} ({imp:.4f})")
            feature_importance = {name: float(imp) for name, imp in feat_imp}
        except Exception:
            pass

    return {
        "model_name": model_name,
        "accuracy": round(float(accuracy), 4),
        "f1_weighted": round(float(f1_w), 4),
        "f1_macro": round(float(f1_macro), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "trained_at": datetime.now().isoformat(),
        "model_type": type(model).__name__,
        "n_features": len(feature_names),
        "feature_names": list(feature_names),
        "feature_importance": feature_importance,
    }


def cross_validate(model, X_train, y_train, model_name: str):
    logger.info(f"🔄 Cross Validation (5-fold) cho {model_name}...")
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_weighted", n_jobs=-1)
    logger.success(f"  CV Scores: {scores}")
    logger.success(f"  Mean: {scores.mean():.4f} ± {scores.std():.4f}")
    return scores.mean(), scores.std()


# ─────────────────────────────────────────────────────────────
# SAVE INDIVIDUAL MODELS & BEST MODEL
# ─────────────────────────────────────────────────────────────
def save_all_models(models: Dict[str, Any], metrics_dict: Dict[str, Any], best_model_name: str):
    """Lưu từng model riêng và model tốt nhất làm traffic_model.joblib"""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Lưu model riêng
    model_paths = {
        "rf": RF_MODEL_PATH,
        "xgb": XGB_MODEL_PATH,
        "lgbm": LGBM_MODEL_PATH,
    }

    for name, model in models.items():
        path = model_paths.get(name)
        if path and model is not None:
            joblib.dump(model, path)
            logger.success(f"  ✅ Saved {name}: {Path(path).name}")

    # Lưu model tốt nhất
    best_model = models[best_model_name]
    joblib.dump(best_model, BEST_MODEL_PATH)
    logger.success(f"  ✅ Best model ({best_model_name}): {Path(BEST_MODEL_PATH).name}")

    # Lưu metrics so sánh
    comparison = {}
    for name, m in metrics_dict.items():
        comparison[name] = {
            "accuracy": m["accuracy"],
            "f1_weighted": m["f1_weighted"],
            "f1_macro": m["f1_macro"],
            "cv_mean": m.get("cv_mean"),
            "cv_std": m.get("cv_std"),
            "model_type": m["model_type"],
        }

    metrics_dict["comparison"] = comparison
    metrics_dict["best_model"] = best_model_name
    metrics_dict["updated_at"] = datetime.now().isoformat()

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2, ensure_ascii=False)

    logger.success(f"  ✅ Saved metrics: {Path(METRICS_PATH).name}")

    # In bảng so sánh
    logger.info("\n" + "=" * 70)
    logger.info("  SO SÁNH HIỆU NĂNG CÁC MODEL")
    logger.info("=" * 70)
    logger.info(f"  {'Model':<10} {'Accuracy':>10} {'F1 Weighted':>13} {'F1 Macro':>10} {'CV Mean':>10}")
    logger.info(f"  {'-'*10} {'-'*10} {'-'*13} {'-'*10} {'-'*10}")
    for name, m in metrics_dict.items():
        if name in ["comparison", "best_model", "updated_at"]:
            continue
        logger.info(f"  {name:<10} {m['accuracy']*100:>9.2f}% {m['f1_weighted']:>13.4f} {m['f1_macro']:>10.4f} {m.get('cv_mean', 0):>9.4f}")
    logger.info(f"  {'='*53}")
    logger.info(f"  🏆 BEST MODEL: {best_model_name.upper()}")
    logger.info("=" * 70)


# ─────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────
def run(tune=False, tune_which="rf"):
    """
    Train tất cả các model và chọn model tốt nhất.
    tune: bool - có tune hyperparameters không
    tune_which: 'rf', 'xgb', 'lgbm', 'all' - model nào được tune
    """
    logger.info("=" * 55)
    logger.info("  SmartTransit AI — Multi-Model Training Pipeline")
    logger.info("=" * 55)

    # Load data
    X_train, y_train, X_test, y_test, feature_names = load_data()

    models = {}
    metrics_dict = {}

    # ─── Random Forest ───
    if tune and tune_which in ["rf", "all"]:
        models["rf"] = tune_model(X_train, y_train, "rf", quick=True)
    else:
        models["rf"] = train_random_forest(X_train, y_train)

    cv_mean, cv_std = cross_validate(models["rf"], X_train, y_train, "Random Forest")
    metrics_dict["rf"] = evaluate_model(models["rf"], X_test, y_test, feature_names, "Random Forest")
    metrics_dict["rf"]["cv_mean"] = round(float(cv_mean), 4)
    metrics_dict["rf"]["cv_std"]  = round(float(cv_std), 4)

    # ─── XGBoost ───
    if XGB_AVAILABLE:
        if tune and tune_which in ["xgb", "all"]:
            models["xgb"] = tune_model(X_train, y_train, "xgb", quick=True)
        else:
            models["xgb"] = train_xgboost(X_train, y_train)

        cv_mean, cv_std = cross_validate(models["xgb"], X_train, y_train, "XGBoost")
        metrics_dict["xgb"] = evaluate_model(models["xgb"], X_test, y_test, feature_names, "XGBoost")
        metrics_dict["xgb"]["cv_mean"] = round(float(cv_mean), 4)
        metrics_dict["xgb"]["cv_std"]  = round(float(cv_std), 4)
    else:
        logger.warning("⏭️  Bỏ qua XGBoost (chưa cài đặt)")

    # ─── LightGBM ───
    if LGBM_AVAILABLE:
        if tune and tune_which in ["lgbm", "all"]:
            models["lgbm"] = tune_model(X_train, y_train, "lgbm", quick=True)
        else:
            models["lgbm"] = train_lightgbm(X_train, y_train)

        cv_mean, cv_std = cross_validate(models["lgbm"], X_train, y_train, "LightGBM")
        metrics_dict["lgbm"] = evaluate_model(models["lgbm"], X_test, y_test, feature_names, "LightGBM")
        metrics_dict["lgbm"]["cv_mean"] = round(float(cv_mean), 4)
        metrics_dict["lgbm"]["cv_std"]  = round(float(cv_std), 4)
    else:
        logger.warning("⏭️  Bỏ qua LightGBM (chưa cài đặt)")

    # Chọn model tốt nhất theo F1 weighted
    valid_models = {k: v for k, v in metrics_dict.items() if k in models}
    best_model_name = max(valid_models.keys(), key=lambda k: valid_models[k]["f1_weighted"])

    # Lưu tất cả
    save_all_models(models, metrics_dict, best_model_name)

    return models[best_model_name], metrics_dict


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="Bật hyperparameter tuning")
    parser.add_argument("--tune-which", choices=["rf", "xgb", "lgbm", "all"], default="rf",
                        help="Model nào sẽ được tune (mặc định: rf)")
    args = parser.parse_args()
    run(tune=args.tune, tune_which=args.tune_which)