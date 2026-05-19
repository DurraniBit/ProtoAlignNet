#!/usr/bin/env python3
"""
Merged training: ExP augmentation pipeline + Prototype-based IntegratedEEGProtoV2
- Uses the ExP class from Training_pipeline.py to obtain per-subject data and inter-augmentation.
- Runs Prototype Discovery (Sinkhorn) and Finetune (LPPC + CE) per subject.
- AMP-enabled, AMP-safe lppc_loss, cosine LR scheduler, label smoothing, gaussian augmentation.
"""

import os
import random
import datetime
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.cuda.amp import autocast, GradScaler

# Import your training pipeline ExP class
# Make sure Training_pipeline.py is in the same directory (or adjust PYTHONPATH)
from Training_pipeline import ExP

# import your prototype model
from eeg_integrated_proto import IntegratedEEGProtoV2

# utils
from utils import load_data_evaluate, numberClassChannel

# ---------------- Config (tweak these) ----------------
DATA_DIR = "/home/Durrani/Projects/CTNet-main/mymat_raw/"  # or your data dir used by ExP
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_SUBJECTS = 9

# High-accuracy HPs (adjust if needed)
HP = {
    "fs": 250,
    "embed_dim": 40,
    "K": 5,
    "beta": 0.95,
    "sinkhorn_reg": 0.05,
    "sinkhorn_iters": 50,
    "batch_size": 32,
    "lr": 0.001,
    "epochs_finetune": 1000,
    "lambda_ppc": 0.8,
    "transformer_heads": 20,
    "transformer_depth": 10,
    "transformer_dropout": 0.3,
    "cnn_f1": 32,
    "cnn_kernel_size": 64,
    "cnn_D": 2,
    "cnn_pooling_size1": 8,
    "cnn_pooling_size2": 8,
    "cnn_dropout_rate": 0.4,
    "cnn_number_channel": 22,
    "input_time_points": 1000,
}

LABEL_SMOOTH = 0.1
GAUSS_STD = 0.01  # small gaussian input noise (optional)

RESULTS_DIR = "training_results"

def save_excel_workbook(sheets_dict, file_path, index=False):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        for sheet_name, df in sheets_dict.items():
            safe_sheet = str(sheet_name)[:31]
            df.to_excel(writer, sheet_name=safe_sheet, index=index)


# ---------------- Utilities ----------------
def sinkhorn(log_alpha, n_iters=50, epsilon=1e-6):
    Q = torch.exp(log_alpha - log_alpha.max())
    Q /= Q.sum()
    N, K = Q.shape
    r = torch.ones(N, device=Q.device) / N
    c = torch.ones(K, device=Q.device) / K
    for _ in range(n_iters):
        Q = Q / (Q.sum(1, keepdim=True) + epsilon) * r.view(-1,1)
        Q = Q / (Q.sum(0, keepdim=True) + epsilon) * c.view(1,-1)
    return Q

class ProtoBank:
    def __init__(self, num_classes, K, D, beta=0.95, device=DEVICE):
        self.num_classes = num_classes
        self.K = K
        self.D = D
        self.beta = beta
        self.device = device
        self.P = F.normalize(torch.randn(num_classes, K, D, device=device), dim=-1)

    def to(self, device):
        self.P = self.P.to(device)

    def update_momentum(self, c, means):
        with torch.no_grad():
            idx = c % self.num_classes
            self.P[idx] = F.normalize(self.beta * self.P[idx] + (1 - self.beta) * means.to(self.P.device), dim=-1)

    def get_all(self):
        return self.P

def lppc_loss(patch_feats, bank, assigned_idx, margin=0.4):
    # AMP-safe: perform heavy ops in float32
    patch_feats_f = patch_feats.float()
    B, N, D = patch_feats_f.shape
    P = bank.get_all().view(-1, D).float()
    sims = patch_feats_f @ P.t()            # (B, N, C*K)
    mask = assigned_idx >= 0
    if not mask.any():
        return torch.tensor(0.0, device=patch_feats.device, dtype=torch.float32)
    pos_idx = assigned_idx.clone()
    pos_idx[~mask] = 0
    b_idx = torch.arange(B, device=patch_feats.device).unsqueeze(1).expand(-1, N)
    n_idx = torch.arange(N, device=patch_feats.device).unsqueeze(0).expand(B, -1)
    pos = sims[b_idx, n_idx, pos_idx]      # (B, N)
    neg = sims.clone()
    neg = neg.to(torch.float32)
    neg[b_idx, n_idx, pos_idx] = -1e9      # safe in float32
    neg_max = neg.max(-1).values
    loss = F.relu(margin + neg_max - pos)
    return loss[mask].mean() if mask.any() else torch.tensor(0.0, device=patch_feats.device, dtype=torch.float32)

# ---------------- Prototype Discovery ----------------
def prototype_discovery(loader, backbone, bank, num_classes, hp):
    backbone.eval()
    device = next(backbone.parameters()).device
    feats_by = {c: [] for c in range(num_classes)}
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Prototype Discovery"):
            x = x.to(device)
            feats = backbone(x)  # (B, Seq, D)
            for b, label in enumerate(y):
                feats_by[int(label.item())].append(feats[b].cpu())
    for c in range(num_classes):
        if not feats_by[c]:
            continue
        all_feats = torch.cat(feats_by[c], dim=0)  # (Total_N, D)
        P_c = bank.P[c % bank.num_classes].to(all_feats.device)  # (K, D)
        S = all_feats @ P_c.t()
        Q = sinkhorn(S / (hp["sinkhorn_reg"] + 1e-12), hp["sinkhorn_iters"])
        denom = Q.sum(0, keepdim=True).t() + 1e-6
        means = (Q.t() @ all_feats) / denom
        bank.update_momentum(c, means)
    return bank

# ---------------- ProtoClassifier ----------------
class ProtoClassifier(nn.Module):
    def __init__(self, bank, num_classes, D):
        super().__init__()
        self.bank = bank
        self.W = nn.Parameter(torch.ones(num_classes, bank.K)/bank.K)
        self.norm = nn.LayerNorm(D)
    def forward(self, patch_feats):
        P = self.bank.get_all()
        B,N,D = patch_feats.shape
        C,K,_ = P.shape
        sims = patch_feats @ P.view(C*K, D).t()
        sims = sims.view(B,N,C,K)
        g = sims.max(1).values
        logits = (self.W.unsqueeze(0) * g).sum(2)
        return logits, g, sims

# ---------------- Single-subject training (uses ExP augmentation) ----------------
def train_subject_with_exp(subject_id:int, exp_cfg:dict):
    """
    subject_id: 1-indexed subject index compatible with ExP
    exp_cfg: dictionary of parameters to pass to ExP constructor (so ExP gets same settings)
    """
    print(f"\n{'='*40}\nTraining subject {subject_id}\n{'='*40}")
    scaler = GradScaler()
    # build ExP and get original data (note: ExP.get_source_data returns arrays shaped (N,1,channels,time))
    exp = ExP(subject_id, DATA_DIR, result_name=f"results_sub{subject_id}", **exp_cfg)
    allData, allLabel, testData, testLabel = exp.get_source_data()
    # allData: (N,1,C,T) -> squeeze to (N, C, T)
    allData = np.squeeze(allData, axis=1)  # (N, C, T)
    testData = np.squeeze(testData, axis=1)
    # standardization already performed by ExP.get_source_data

    num_classes = len(np.unique(allLabel))
    print("Data shapes (train, test):", allData.shape, testData.shape, "Num classes:", num_classes)

    # Create PyTorch tensors / loaders
    X_train = torch.tensor(allData, dtype=torch.float32)
    y_train = torch.tensor(allLabel - 1, dtype=torch.long)   # ✅ convert to 0-based
    X_test  = torch.tensor(testData, dtype=torch.float32)
    y_test  = torch.tensor(testLabel - 1, dtype=torch.long)  # ✅ convert to 0-based
      

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=HP["batch_size"], shuffle=True)
    test_loader  = DataLoader(TensorDataset(X_test, y_test), batch_size=HP["batch_size"], shuffle=False)

    # instantiate model & bank
    model = IntegratedEEGProtoV2(hp=HP, num_classes=num_classes).to(DEVICE)
    bank = ProtoBank(num_classes, HP["K"], HP["embed_dim"], HP["beta"], DEVICE)

    # Stage 1: prototype discovery
    bank = prototype_discovery(train_loader, model, bank, num_classes, HP)
    print("Prototype discovery finished.")

    # Stage 2: finetune with augmentation from ExP.interaug
    clf = ProtoClassifier(bank, num_classes, HP["embed_dim"]).to(DEVICE)

    # optimizer + scheduler
    params = list(model.parameters()) + list(clf.parameters())
    optimizer = torch.optim.AdamW(params, lr=HP["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=HP["epochs_finetune"], eta_min=1e-6)

    # criterion with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)

    best_acc = 0.0
    best_epoch = 0
    best_true = None
    best_pred = None

    # We'll use ExP.interaug inside training loop to create augmented samples
    for epoch in range(HP["epochs_finetune"]):
        model.train(); clf.train()
        total = correct = 0
        for x_batch, y_batch in train_loader:
            # x_batch: (B, C, T)
            x_batch = x_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            # optionally add small gaussian noise
            x_batch = x_batch + GAUSS_STD * torch.randn_like(x_batch)

            # Use ExP.interaug to generate extra augmented data per batch (requires numpy arrays)
            # We'll call ExP.interaug once per epoch on full dataset for richer augmentation,
            # but to keep GPU memory ok, use a smaller augmented batch merged with x_batch.
            # Convert to numpy expected by ExP.interaug: ExP expects shape (N,1,C,T) and labels 1-based.
            try:
                aug_data_np, aug_label_tensor = exp.interaug(exp.allData, exp.allLabel)
                # aug_data_np is a CUDA tensor according to ExP.interaug; move to CPU numpy if necessary:
                if isinstance(aug_data_np, torch.Tensor):
                    aug_data_np = aug_data_np.detach().cpu().numpy()
                    aug_label = aug_label_tensor.detach().cpu().numpy()
                else:
                    aug_label = aug_label_tensor
                # squeeze extra dim
                aug_data_np = np.squeeze(aug_data_np, axis=1)  # (N_aug, C, T)
                # make a small random subset of augmentations to append
                subset = np.random.choice(len(aug_data_np), min(len(aug_data_np), x_batch.size(0)), replace=False)
                aug_x = torch.tensor(aug_data_np[subset], dtype=torch.float32).to(DEVICE)
                aug_y = torch.tensor(aug_label[subset], dtype=torch.long).to(DEVICE)
                # concat
                x_train_batch = torch.cat([x_batch, aug_x], dim=0)
                y_train_batch = torch.cat([y_batch, aug_y], dim=0)
            except Exception:
                # fallback: no augmentation if ExP.interaug fails
                x_train_batch = x_batch
                y_train_batch = y_batch

            optimizer.zero_grad()
            with autocast():
                feats = model(x_train_batch)        # expected shape (B2, Seq, D) where Seq from CNN pooling
                logits, _, sims = clf(feats)
                # assign prototype indices per sample/time-step (AMP-safe later)
                B2, N, D = feats.shape
                C, K, _ = bank.P.shape
                assigned = torch.full((B2, N), -1, dtype=torch.long)
                # assigned uses class-specific nearest prototype: only valid for samples with known class label
                for b in range(B2):
                    c_idx = int(y_train_batch[b].item())
                    assigned[b] = sims[b, :, c_idx, :].argmax(1) + c_idx * K
                loss_ppc = lppc_loss(feats, bank, assigned)
                loss_ce = criterion(logits, y_train_batch)
                loss = loss_ce + HP["lambda_ppc"] * loss_ppc

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            pred = logits.argmax(1)
            correct += (pred == y_train_batch).sum().item()
            total += y_train_batch.size(0)

        train_acc = correct / total if total else 0.0
        scheduler.step()

        # validation / test
        model.eval(); clf.eval()
        tot_test = cor_test = 0
        pred_batches = []
        true_batches = []
        with torch.no_grad():
            for x_t, y_t in test_loader:
                x_t = x_t.to(DEVICE)
                y_t = y_t.to(DEVICE)
                feats_t = model(x_t)
                logits_t, _, _ = clf(feats_t)
                pred_t = logits_t.argmax(1)
                pred_batches.append(pred_t.detach().cpu())
                true_batches.append(y_t.detach().cpu())
                cor_test += (pred_t == y_t).sum().item()
                tot_test += y_t.size(0)
        pred_t_all = torch.cat(pred_batches) if pred_batches else torch.empty(0, dtype=torch.long)
        true_t_all = torch.cat(true_batches) if true_batches else torch.empty(0, dtype=torch.long)
        test_acc = cor_test / tot_test if tot_test else 0.0

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            best_true = y_test.detach().cpu().numpy().astype(int).copy()
            best_pred = pred_t_all.detach().cpu().numpy().astype(int).copy()
            torch.save({
                "model": model.state_dict(),
                "clf": clf.state_dict(),
                "bank": bank.P.cpu()
            }, f"subject_{subject_id}_best.pth")

        print(f"Sub {subject_id} Epoch {epoch+1}/{HP['epochs_finetune']}: TrainAcc={train_acc*100:.2f}%, TestAcc={test_acc*100:.2f}%, Best={best_acc*100:.2f}%")

    return best_acc, best_epoch, best_true, best_pred

# ---------------- Main loop ----------------
if __name__ == "__main__":
    # ExP config: match Training_pipeline expectations
    exp_cfg = dict(
        epochs=1000,
        number_aug=3,
        number_seg=8,
        gpus=[0],
        evaluate_mode='subject-dependent',   #for subject independent write LOSO
        heads=4,
        emb_size=48,
        depth=6,
        dataset_type='A',
        eeg1_f1=20,
        eeg1_kernel_size=64,
        eeg1_D=2,
        eeg1_pooling_size1=8,
        eeg1_pooling_size2=8,
        eeg1_dropout_rate=0.4,
        flatten_eeg1=600,
        validate_ratio=0.2,
        learning_rate=0.001,
        batch_size=72,
    )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics_rows = []
    pred_true_sheets = {}
    true_label_sheets = {}

    per_sub_accs = []
    per_sub_epochs = []
    for s in range(1, N_SUBJECTS+1):
        # set seeds per-subject for reproducibility
        seed = 42 + s
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        acc, epoch, y_true, y_pred = train_subject_with_exp(s, exp_cfg)
        per_sub_accs.append(acc * 100)
        per_sub_epochs.append(epoch)

        metrics_rows.append({
            "subject": s,
            "accuracy": acc * 100,
            "best_epoch": epoch
        })

        if y_true is not None and y_pred is not None:
            pred_true_sheets[f"subject_{s}"] = pd.DataFrame({
                "true_label": y_true,
                "pred_label": y_pred
            })
            true_label_sheets[f"subject_{s}"] = pd.DataFrame({
                "true_label": y_true
            })

    mean_acc = np.mean(per_sub_accs)
    std_acc = np.std(per_sub_accs)
    print("="*40)
    print("Per-subject accuracies:", [round(a,2) for a in per_sub_accs])
    print(f"Average accuracy: {mean_acc:.2f}% ± {std_acc:.2f}%")
    print("Best epochs:", per_sub_epochs)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df = pd.concat([
        metrics_df,
        pd.DataFrame([
            {"subject": "mean", "accuracy": mean_acc, "best_epoch": np.nan},
            {"subject": "std", "accuracy": std_acc, "best_epoch": np.nan},
        ])
    ], ignore_index=True)

    metrics_path = os.path.join(RESULTS_DIR, "accuracy_summary.xlsx")
    pred_true_path = os.path.join(RESULTS_DIR, "pred_true.xlsx")
    true_label_path = os.path.join(RESULTS_DIR, "true_label.xlsx")

    save_excel_workbook({"summary": metrics_df}, metrics_path, index=False)
    if pred_true_sheets:
        save_excel_workbook(pred_true_sheets, pred_true_path, index=False)
    if true_label_sheets:
        save_excel_workbook(true_label_sheets, true_label_path, index=False)

    print("Saved Excel files:")
    print(" -", metrics_path)
    print(" -", pred_true_path)
    print(" -", true_label_path)
