"""
SmartTransit AI — Deep Learning Training (LSTM/GRU) + ONNX Export
Train LSTM model cho phân loại chuỗi thời gian, export sang ONNX cho inference nhẹ.
"""

import os
import sys
import json
import joblib
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from dotenv import load_dotenv
from loguru import logger

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from shared.features import FEATURE_COLS, TARGET_COL, CONGESTION_LABELS  # noqa: E402

MODEL_DIR = ROOT / "ai_core" / "models"
LSTM_MODEL_PATH = str(MODEL_DIR / "traffic_lstm.onnx")
LSTM_PT_PATH = str(MODEL_DIR / "traffic_lstm.pt")
METRICS_PATH = str(MODEL_DIR / "metrics.json")

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"🖥️  Using device: {DEVICE}")


# ─────────────────────────────────────────────────────────────
# LSTM MODEL DEFINITION
# ─────────────────────────────────────────────────────────────
class TrafficLSTM(nn.Module):
    """
    LSTM classifier cho dự báo kẹt xe.
    Input: (batch, seq_len, n_features)
    Output: (batch, num_classes)
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
        )
        
        # Fully connected layers
        lstm_output_size = hidden_size * self.num_directions
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
    
    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        batch_size = x.size(0)
        
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers * self.num_directions, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers * self.num_directions, batch_size, self.hidden_size).to(x.device)
        
        # LSTM forward
        out, _ = self.lstm(x, (h0, c0))
        
        # Take last time step output
        out = out[:, -1, :]  # (batch, hidden_size * num_directions)
        
        # Fully connected
        out = self.fc(out)
        return out


class TrafficGRU(nn.Module):
    """GRU variant (nhẹ hơn LSTM)."""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
        )
        
        lstm_output_size = hidden_size * self.num_directions
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
    
    def forward(self, x):
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers * self.num_directions, batch_size, self.hidden_size).to(x.device)
        
        out, _ = self.gru(x, h0)
        out = out[:, -1, :]
        out = self.fc(out)
        return out


# ─────────────────────────────────────────────────────────────
# TRAINING UTILITIES
# ─────────────────────────────────────────────────────────────
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_X, batch_y in dataloader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * batch_X.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == batch_y).sum().item()
        total += batch_y.size(0)
    
    return total_loss / total, correct / total


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            total_loss += loss.item() * batch_X.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_y).sum().item()
            total += batch_y.size(0)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())
    
    return total_loss / total, correct / total, np.array(all_preds), np.array(all_targets)


# ─────────────────────────────────────────────────────────────
# EXPORT TO ONNX
# ─────────────────────────────────────────────────────────────
def export_to_onnx(model, input_size: int, seq_len: int, output_path: str):
    """Export PyTorch model to ONNX format."""
    logger.info(f"📦 Exporting model to ONNX: {output_path}")
    
    model.eval()
    dummy_input = torch.randn(1, seq_len, input_size).to(DEVICE)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    
    # Verify ONNX model
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    
    logger.success(f"  ✅ ONNX model saved and verified: {Path(output_path).name}")
    
    return output_path


# ─────────────────────────────────────────────────────────────
# MAIN TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────
def run_dl_training(
    seq_len: int = 12,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    bidirectional: bool = True,
    batch_size: int = 256,
    learning_rate: float = 0.001,
    epochs: int = 30,
    patience: int = 7,
    model_type: str = "lstm",  # "lstm" or "gru"
):
    """
    Train LSTM/GRU model và export sang ONNX.
    """
    from ai_core.src.sequence_data import run_sequence_pipeline
    
    logger.info("=" * 55)
    logger.info(f"  SmartTransit AI — {model_type.upper()} Training + ONNX Export")
    logger.info("=" * 55)
    
    # 1. Prepare sequence data
    X_train, y_train, X_test, y_test, scaler = run_sequence_pipeline(seq_len=seq_len)
    
    n_features = X_train.shape[2]
    logger.info(f"  Input shape: {X_train.shape} | Features: {n_features}")
    
    # 2. Create DataLoaders
    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train).long()
    )
    test_dataset = TensorDataset(
        torch.from_numpy(X_test),
        torch.from_numpy(y_test).long()
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # 3. Initialize model
    if model_type.lower() == "gru":
        model = TrafficGRU(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=4,
            dropout=dropout,
            bidirectional=bidirectional,
        )
    else:
        model = TrafficLSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=4,
            dropout=dropout,
            bidirectional=bidirectional,
        )
    
    model = model.to(DEVICE)
    logger.info(f"  Model: {model_type.upper()} | Params: {count_parameters(model):,}")
    
    # 4. Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )
    
    # 5. Training loop with early stopping
    best_f1 = 0
    best_epoch = 0
    no_improve = 0
    
    logger.info(f"🏋️  Training for {epochs} epochs (patience={patience})...")
    
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        test_loss, test_acc, preds, targets = evaluate(model, test_loader, criterion, DEVICE)
        
        # Calculate F1
        from sklearn.metrics import f1_score
        f1_w = f1_score(targets, preds, average="weighted")
        f1_macro = f1_score(targets, preds, average="macro")
        
        scheduler.step(f1_w)
        
        logger.info(
            f"  Epoch {epoch:3d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f} | "
            f"F1-w: {f1_w:.4f} F1-m: {f1_macro:.4f}"
        )
        
        # Early stopping & save best
        if f1_w > best_f1:
            best_f1 = f1_w
            best_epoch = epoch
            no_improve = 0
            # Save best PyTorch model
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": {
                    "model_type": model_type,
                    "input_size": n_features,
                    "hidden_size": hidden_size,
                    "num_layers": num_layers,
                    "num_classes": 4,
                    "dropout": dropout,
                    "bidirectional": bidirectional,
                    "seq_len": seq_len,
                },
                "scaler": scaler,
                "metrics": {
                    "accuracy": float(test_acc),
                    "f1_weighted": float(f1_w),
                    "f1_macro": float(f1_macro),
                }
            }, LSTM_PT_PATH)
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.warning(f"  ⏹️ Early stopping at epoch {epoch} (best at {best_epoch})")
                break
    
    # 6. Load best model and evaluate
    checkpoint = torch.load(LSTM_PT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc, preds, targets = evaluate(model, test_loader, criterion, DEVICE)
    f1_w = f1_score(targets, preds, average="weighted")
    f1_macro = f1_score(targets, preds, average="macro")
    
    logger.success(f"\n{'='*50}")
    logger.success(f"  FINAL TEST RESULTS ({model_type.upper()})")
    logger.success(f"{'='*50}")
    logger.success(f"  Accuracy       : {test_acc:.4f} ({test_acc*100:.2f}%)")
    logger.success(f"  F1 (weighted)  : {f1_w:.4f}")
    logger.success(f"  F1 (macro)     : {f1_macro:.4f}")
    
    from sklearn.metrics import classification_report, confusion_matrix
    logger.info(f"\n{classification_report(targets, preds, target_names=list(CONGESTION_LABELS.values()))}")
    cm = confusion_matrix(targets, preds)
    logger.info(f"Confusion Matrix:\n{cm}")
    
    # 7. Export to ONNX
    export_to_onnx(model, n_features, seq_len, LSTM_MODEL_PATH)
    
    # 8. Save metrics to metrics.json (merge with existing)
    dl_metrics = {
        "dl": {
            "model_name": f"{model_type.upper()}",
            "accuracy": round(float(test_acc), 4),
            "f1_weighted": round(float(f1_w), 4),
            "f1_macro": round(float(f1_macro), 4),
            "confusion_matrix": cm.tolist(),
            "trained_at": datetime.now().isoformat(),
            "model_type": f"{model_type.upper()}",
            "n_features": n_features,
            "feature_names": list(FEATURE_COLS),
            "seq_len": seq_len,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "bidirectional": bidirectional,
            "cv_mean": None,  # DL không dùng CV
            "cv_std": None,
        }
    }
    
    # Merge with existing metrics.json
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            existing = json.load(f)
    else:
        existing = {}
    
    existing.update(dl_metrics)
    
    # Update comparison table
    if "comparison" not in existing:
        existing["comparison"] = {}
    existing["comparison"][f"dl_{model_type.lower()}"] = {
        "accuracy": round(float(test_acc), 4),
        "f1_weighted": round(float(f1_w), 4),
        "f1_macro": round(float(f1_macro), 4),
        "model_type": f"{model_type.upper()}",
    }
    
    # Update best_model if DL is better
    best_f1_so_far = 0
    best_name = None
    for key, val in existing.get("comparison", {}).items():
        if val.get("f1_weighted", 0) > best_f1_so_far:
            best_f1_so_far = val["f1_weighted"]
            best_name = key
    
    if best_name:
        existing["best_model"] = best_name
    existing["updated_at"] = datetime.now().isoformat()
    
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)
    
    logger.success(f"  ✅ Updated metrics.json with DL results")
    logger.success("✅ Deep Learning training hoàn thành!")
    
    return model, {
        "accuracy": float(test_acc),
        "f1_weighted": float(f1_w),
        "f1_macro": float(f1_macro),
        "confusion_matrix": cm.tolist(),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=12, help="Sequence length")
    parser.add_argument("--hidden", type=int, default=128, help="Hidden size")
    parser.add_argument("--layers", type=int, default=2, help="Number of LSTM layers")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--batch", type=int, default=256, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=30, help="Max epochs")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience")
    parser.add_argument("--model", choices=["lstm", "gru"], default="lstm", help="Model type")
    args = parser.parse_args()
    
    run_dl_training(
        seq_len=args.seq_len,
        hidden_size=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
        batch_size=args.batch,
        learning_rate=args.lr,
        epochs=args.epochs,
        patience=args.patience,
        model_type=args.model,
    )