#!/usr/bin/env python3
"""
Integrated Interpretable EEG Motor Imagery Classification Model - Fixed Full Script

Fixes:
 - consistent tensor shapes: dataset -> (1, C, T), batch -> (B, 1, C, T)
 - backbone accepts (B,1,C,T) and outputs (B, Seq_Len, embed_dim)
 - prototype discovery and finetune end-to-end

Usage:
    python eeg_integrated_proto_fixed.py --data-dir /path/to/matfiles --dataset bci2a --mode train
"""

import os
import argparse
import random
from pathlib import Path
from tqdm import tqdm
import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from einops.layers.torch import Rearrange
from einops import rearrange

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- Hyperparameters ----------------
HP = {
    "fs": 250,
    "embed_dim": 128,
    "K": 4,  # prototypes per class
    "beta": 0.99,
    "sinkhorn_reg": 0.05,
    "sinkhorn_iters": 50,
    "batch_size": 32,
    "lr": 3e-4,
    "epochs_finetune": 20,
    "lambda_ppc": 0.8,
    "transformer_heads": 4,
    "transformer_depth": 2,
    "transformer_dropout": 0.3,
    # CNN params (Model 1 style)
    "cnn_f1": 20,
    "cnn_kernel_size": 64,
    "cnn_D": 2,
    "cnn_pooling_size1": 8,
    "cnn_pooling_size2": 8,
    "cnn_dropout_rate": 0.3,
    "cnn_number_channel": 22,
    "input_time_points": 1000,  # default; will be updated by main() from sample
}

# ---------------- Dataset ----------------
class BCI2aDataset(Dataset):
    """
    Loads .mat files that either contain:
     - raw: (trials, channels, time)
     - or a single (channels, time) / (time, channels) array per file
    Returns per-sample tensor shaped (1, Channels, Time) and label long tensor.
    """
    def __init__(self, mat_paths, hp=None, preprocess=True):
        self.mat_paths = mat_paths
        self.hp = hp or HP
        self.preprocess = preprocess
        self.samples = []
        self.labels = []

        for path in mat_paths:
            try:
                mat = scipy.io.loadmat(path)
            except Exception as e:
                print(f"Failed to load {path}: {e}")
                continue

            raw = None
            lbl = None

            # Heuristics: common keys
            for k in ["data", "X", "EEG", "cnt", "signal", "eeg", "DATA"]:
                if k in mat:
                    raw = mat[k]
                    break

            # Try to find label arrays
            for k in ["label", "y", "Y", "Labels", "trial_y"]:
                if k in mat:
                    try:
                        lbl = np.array(mat[k]).squeeze()
                    except:
                        lbl = None
                    break

            # If nothing matched, try any ndarray in mat (best-effort)
            if raw is None:
                for k, v in mat.items():
                    if isinstance(v, np.ndarray) and v.ndim >= 2:
                        # pick array where one dimension is > 10 (time)
                        if v.shape[-1] > 50 or v.shape[0] > 50:
                            raw = v
                            break

            if raw is None:
                print(f"Warning: No usable data array in {path}. keys: {list(mat.keys())}")
                continue

            raw = np.asarray(raw, dtype=np.float32)

            # If raw contains trials dimension
            if raw.ndim == 3:
                # shape: (trials, channels, time)
                n_trials, n_chan, n_time = raw.shape
                # labels array might correspond to trials
                if lbl is None:
                    # fallback: use zeros or cyclic labels
                    lbl = np.zeros(n_trials, dtype=int)
                lbl = np.array(lbl).astype(int).squeeze()
                if lbl.ndim == 0:
                    lbl = np.full(n_trials, int(lbl), dtype=int)
                for i in range(n_trials):
                    self.samples.append(raw[i])
                    self.labels.append(int(lbl[i]) if i < len(lbl) else 0)

            elif raw.ndim == 2:
                # could be (channels, time) or (time, channels)
                # choose orientation so channels <= 128 and time >= 50
                if raw.shape[0] <= raw.shape[1]:
                    # (channels, time)
                    data = raw
                else:
                    data = raw.T
                self.samples.append(data)
                self.labels.append(int(lbl) if (lbl is not None and np.ndim(lbl) == 0) else 0)
            else:
                print(f"Skipping {path}: unexpected array ndim={raw.ndim}")
                continue

        # normalize labels to start at 0
        if len(self.labels) > 0:
            labs = np.array(self.labels, dtype=int)
            if labs.min() > 0:
                labs = labs - labs.min()
            self.labels = labs.tolist()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data = self.samples[idx]  # expected shape (C, T)
        label = int(self.labels[idx]) if idx < len(self.labels) else 0

        data = np.asarray(data, dtype=np.float32)
        # ensure shape (C, T)
        if data.ndim != 2:
            raise ValueError(f"Sample {idx} has unexpected ndim {data.ndim}")

        C, T = data.shape
        expected_T = self.hp.get("input_time_points", HP["input_time_points"])

        if T < expected_T:
            data = np.pad(data, ((0, 0), (0, expected_T - T)), mode="constant")
        elif T > expected_T:
            data = data[:, :expected_T]

        # final shape: (1, C, T)
        data = np.expand_dims(data, axis=0)
        return torch.tensor(data, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


# ---------------- Backbone (CNN + projection) ----------------
class Model1CNNBackbone(nn.Module):
    """
    CNN backbone that accepts (B, 1, C, T) and outputs (B, Seq_Len, embed_dim).
    """
    def __init__(self, hp=HP):
        super().__init__()
        self.hp = hp
        f1 = hp["cnn_f1"]
        k = hp["cnn_kernel_size"]
        D = hp["cnn_D"]
        pooling_size1 = hp["cnn_pooling_size1"]
        pooling_size2 = hp["cnn_pooling_size2"]
        dropout_rate = hp["cnn_dropout_rate"]
        number_channel = hp["cnn_number_channel"]

        f2 = D * f1

        # Block 1: temporal conv (1 x kernel)
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, (1, k), stride=1, padding='same', bias=False),
            nn.BatchNorm2d(f1)
        )
        # Block 2: depthwise spatial conv across channels
        # This conv uses kernel (number_channel, 1) to mix across channels -> output height 1
        self.block2 = nn.Sequential(
            nn.Conv2d(f1, f2, (number_channel, 1), stride=1, groups=f1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, pooling_size1)),
            nn.Dropout(dropout_rate)
        )
        # Block 3: separable temporal conv
        self.block3 = nn.Sequential(
            nn.Conv2d(f2, f2, (1, 16), stride=1, padding='same', bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, pooling_size2)),
            nn.Dropout(dropout_rate)
        )

        # final projection: from f2 to embed_dim for each time-step
        self.projection = nn.Sequential(
            # will rearrange after cnn to (B, Seq_Len, f2)
            nn.Linear(f2, hp["embed_dim"])
        )

        # compute output sequence length (best-effort)
        T = hp.get("input_time_points", HP["input_time_points"])
        seq_len = T
        seq_len = (seq_len + pooling_size1 - 1) // pooling_size1
        seq_len = (seq_len + pooling_size2 - 1) // pooling_size2
        self.output_seq_len = seq_len
        self.output_channels = f2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept shapes:
        # (B, 1, C, T)  - expected
        # (B, C, T)     - convert to (B,1,C,T)
        # (B, C, 1, T)  - try to permute to (B,1,C,T)
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (B, C, T) -> (B,1,C,T)
        elif x.ndim == 4:
            # if channel dim is not 1 at index 1 but there's a singleton at dim2,
            # handle (B, C, 1, T) -> (B,1,C,T)
            if x.shape[1] != 1 and x.shape[2] == 1:
                x = x.permute(0, 2, 1, 3).contiguous()  # -> (B,1,C,T)
        else:
            raise ValueError(f"Backbone received unexpected input ndim={x.ndim}")

        # At this point: x is (B,1,C,T)
        # pass through CNN blocks
        x = self.block1(x)   # (B, f1, C, T)  (padding='same' keeps dims)
        x = self.block2(x)   # (B, f2, 1, T')  after block2 pooling
        x = self.block3(x)   # (B, f2, 1, Seq_Len)

        # Remove the spatial height dim (should be 1)
        if x.shape[2] == 1:
            x = x.squeeze(2)  # (B, f2, Seq_Len)
        else:
            # defensive: if height >1, collapse with flatten
            x = x.mean(dim=2)

        # transpose to (B, Seq_Len, f2)
        x = x.permute(0, 2, 1).contiguous()

        # project features (apply linear to last dim)
        x = self.projection(x)  # (B, Seq_Len, embed_dim)
        return x


# ---------------- Transformer components ----------------
class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        assert emb_size % num_heads == 0
        self.head_dim = emb_size // num_heads

        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        b, n, emb = x.shape
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)

        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.masked_fill_(~mask, fill_value)

        scaling = self.head_dim ** 0.5
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)

        out = torch.einsum('bhqk, bhkd -> bhqd', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out

class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )

class ResidualAdd(nn.Module):
    def __init__(self, fn, emb_size, drop_p):
        super().__init__()
        self.fn = fn
        self.drop = nn.Dropout(drop_p)
        self.layernorm = nn.LayerNorm(emb_size)

    def forward(self, x, **kwargs):
        x_input = x
        res = self.fn(x, **kwargs)
        out = self.layernorm(self.drop(res) + x_input)
        return out

class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, emb_size, num_heads, drop_p, forward_expansion=4, forward_drop_p=0.5):
        super().__init__(
            ResidualAdd(
                MultiHeadAttention(emb_size, num_heads, drop_p),
                emb_size, drop_p
            ),
            ResidualAdd(
                FeedForwardBlock(emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                emb_size, drop_p
            )
        )

class PositionalEncoding(nn.Module):
    def __init__(self, embedding_dim, max_length=1024, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.encoding = nn.Parameter(torch.randn(1, max_length, embedding_dim))

    def forward(self, x):
        seq_len = x.shape[1]
        x = x + self.encoding[:, :seq_len, :]
        return self.dropout(x)


# ---------------- Integrated Model ----------------
class IntegratedEEGProtoV2(nn.Module):
    def __init__(self, hp=HP, num_classes=4):
        super().__init__()
        self.hp = hp
        self.num_classes = num_classes

        self.cnn_backbone = Model1CNNBackbone(hp=hp)

        max_len = max(self.cnn_backbone.output_seq_len, 128)
        self.pos_embed = PositionalEncoding(hp["embed_dim"], max_length=max_len, dropout=hp["transformer_dropout"])
        self.transformer = nn.Sequential(*[
            TransformerEncoderBlock(
                emb_size=hp["embed_dim"],
                num_heads=hp["transformer_heads"],
                drop_p=hp["transformer_dropout"]
            ) for _ in range(hp["transformer_depth"])
        ])
        self.norm = nn.LayerNorm(hp["embed_dim"])

    def forward(self, raw_eeg):
        # raw_eeg expected shape (B,1,C,T)
        feats = self.cnn_backbone(raw_eeg)  # (B, Seq_Len, D)
        feats = self.pos_embed(feats)
        feats = self.transformer(feats)
        feats = self.norm(feats)
        return feats  # (B, Seq_Len, D)


# ---------------- Prototype Bank & Loss ----------------
def sinkhorn(log_alpha, n_iters=50, epsilon=1e-6):
    """Simple Sinkhorn on non-negative matrix"""
    Q = torch.exp(log_alpha - log_alpha.max())
    Q /= Q.sum()
    N, K = Q.shape
    r = torch.ones(N, device=Q.device) / N
    c = torch.ones(K, device=Q.device) / K
    for _ in range(n_iters):
        Q = Q / (Q.sum(1, keepdim=True) + epsilon) * r.view(-1, 1)
        Q = Q / (Q.sum(0, keepdim=True) + epsilon) * c.view(1, -1)
    return Q

class ProtoBank:
    def __init__(self, num_classes, K, D, beta=0.99, device=DEVICE):
        self.num_classes = num_classes
        self.K = K
        self.D = D
        self.beta = beta
        self.device = device
        # P: (C, K, D)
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
    # patch_feats: (B, N, D)
    B, N, D = patch_feats.shape
    P = bank.get_all().view(-1, D)  # (C*K, D)
    sims = patch_feats @ P.t()  # (B, N, C*K)

    mask = assigned_idx >= 0
    if not mask.any():
        return torch.tensor(0.0, device=patch_feats.device)

    pos_idx = assigned_idx.clone()
    pos_idx[~mask] = 0
    # indexing to shape (B,N)
    b_idx = torch.arange(B, device=patch_feats.device).unsqueeze(1).expand(-1, N)
    n_idx = torch.arange(N, device=patch_feats.device).unsqueeze(0).expand(B, -1)

    pos = sims[b_idx, n_idx, pos_idx]
    neg = sims.clone()
    # set positives to large negative
    neg[b_idx, n_idx, pos_idx] = -1e9
    neg_max = neg.max(-1).values
    loss = F.relu(margin + neg_max - pos)
    return loss[mask].mean() if mask.any() else torch.tensor(0.0, device=patch_feats.device)


# ---------------- Prototype Discovery ----------------
def prototype_discovery(loader, backbone, bank, class_to_idx, hp=HP):
    backbone.eval()
    device = next(backbone.parameters()).device
    feats_by = {c: [] for c in range(len(class_to_idx))}

    with torch.no_grad():
        for raw_eeg, labels in tqdm(loader, desc="Stage 1: Prototype Discovery"):
            raw_eeg = raw_eeg.to(device)
            feats = backbone(raw_eeg)  # (B, Seq_Len, D)
            for b, l in enumerate(labels):
                c = int(l.item())
                feats_by.setdefault(c, [])
                feats_by[c].append(feats[b].cpu())  # (Seq_Len, D)

    print("Classes seen during prototype discovery:", sorted([k for k in feats_by.keys() if feats_by[k]]))

    for c in sorted(feats_by.keys()):
        if not feats_by[c]:
            continue
        all_feats = torch.cat(feats_by[c], dim=0)  # (Total_N, D)
        P_c = bank.P[c % bank.num_classes].to(all_feats.device)  # (K, D)

        # similarity S: (Total_N, K)
        S = all_feats @ P_c.t()
        Q = sinkhorn(S / (hp["sinkhorn_reg"] + 1e-12), hp["sinkhorn_iters"])  # (Total_N, K)

        denom = Q.sum(0, keepdim=True).t() + 1e-6  # (K, 1)
        means = (Q.t() @ all_feats) / denom  # (K, D)
        bank.update_momentum(c, means)

    return bank


# ---------------- Classifier ----------------
class ProtoClassifier(nn.Module):
    def __init__(self, bank, num_classes, D):
        super().__init__()
        self.bank = bank
        self.W = nn.Parameter(torch.ones(num_classes, bank.K) / bank.K)
        self.norm = nn.LayerNorm(D)

    def forward(self, patch_feats):
        # patch_feats: (B, N, D)
        P = self.bank.get_all()  # (C, K, D)
        B, N, D = patch_feats.shape
        C, K, _ = P.shape

        sims = patch_feats @ P.view(C * K, D).t()  # (B, N, C*K)
        sims = sims.view(B, N, C, K)  # (B,N,C,K)

        g = sims.max(1).values  # (B, C, K)
        logits = (self.W.unsqueeze(0) * g).sum(2)  # (B,C)
        return logits, g, sims


# ---------------- Training / Evaluation ----------------
def finetune(train, val, backbone, bank, class_to_idx, hp=HP):
    device = next(backbone.parameters()).device
    num_classes = len(class_to_idx)
    clf = ProtoClassifier(bank, num_classes, hp["embed_dim"]).to(device)
    opt = torch.optim.AdamW(list(backbone.parameters()) + list(clf.parameters()), lr=hp["lr"])
    ce = nn.CrossEntropyLoss()
    best = 0.0

    for ep in range(hp["epochs_finetune"]):
        backbone.train(); clf.train()
        tot = cor = 0; loss_sum = 0.0
        for raw_eeg, labels in tqdm(train, desc=f"Stage 2: Finetune Epoch {ep}"):
            raw_eeg, labels = raw_eeg.to(device), labels.to(device)
            feats = backbone(raw_eeg)  # (B, N, D)
            logits, _, sims = clf(feats)

            loss_ce = ce(logits, labels)

            B, N, D = feats.shape
            C, K, _ = bank.P.shape
            assigned = torch.full((B, N), -1, dtype=torch.long, device=device)

            # assign each time-step to nearest prototype within its correct class
            for b in range(B):
                c = int(labels[b].item())
                class_sims = sims[b, :, c, :]  # (N, K)
                local_idx = class_sims.argmax(1)  # (N,)
                start = c * K
                assigned[b] = local_idx + start

            loss_ppc = lppc_loss(feats, bank, assigned)
            loss = loss_ce + hp["lambda_ppc"] * loss_ppc

            opt.zero_grad(); loss.backward(); opt.step()

            tot += labels.size(0)
            cor += (logits.argmax(1) == labels).sum().item()
            loss_sum += loss.item() * labels.size(0)

        tr_acc = cor / tot if tot else 0.0
        val_acc = evaluate(val, backbone, clf)
        avg_loss = loss_sum / tot if tot else 0.0
        print(f"Epoch {ep}: Train Acc={tr_acc:.3f}, Val Acc={val_acc:.3f}, Loss={avg_loss:.4f}")

        if val_acc > best:
            best = val_acc
            torch.save({"backbone": backbone.state_dict(), "clf": clf.state_dict(), "bank": bank.P.cpu()}, "best_integrated_proto_v2_eeg.pth")

    return best


def evaluate(loader, backbone, clf):
    backbone.eval(); clf.eval()
    tot = cor = 0
    device = next(backbone.parameters()).device
    with torch.no_grad():
        for raw_eeg, labels in loader:
            raw_eeg, labels = raw_eeg.to(device), labels.to(device)
            logits = clf(backbone(raw_eeg))[0]
            pred = logits.argmax(1)
            tot += labels.size(0); cor += (pred == labels).sum().item()
    return cor / tot if tot else 0.0


# ---------------- CLI / Main ----------------
def parse_args():
    P = argparse.ArgumentParser(description="Integrated EEG Prototype Model V2 (fixed)")
    P.add_argument("--data-dir", default="./data", help="Directory containing .mat files")
    P.add_argument("--dataset", default="bci2a", choices=["bci2a", "bci2b"], help="Dataset type")
    P.add_argument("--mode", default="train", choices=["train", "eval"], help="Run mode")
    return P.parse_args()


def main():
    a = parse_args(); hp = HP.copy()

    if a.dataset == "bci2a":
        num_cls = 4
        hp["cnn_number_channel"] = 22
    else:
        num_cls = 2
        hp["cnn_number_channel"] = 3
    # discover .mat files
    mats = sorted(Path(a.data_dir).glob("S*.mat"))
    if not mats:
        print(f"Warning: No S*.mat files found in {a.data_dir}. Trying all *.mat files.")
        mats = sorted(Path(a.data_dir).glob("*.mat"))
        if not mats:
            raise ValueError(f"No .mat files found in data directory: {a.data_dir}")

    paths = [str(m) for m in mats]
    random.shuffle(paths)
    split = int(0.8 * len(paths))
    tr = [paths[i] for i in range(split)]
    va = [paths[i] for i in range(split, len(paths))]

    print(f"Training files: {len(tr)}, Validation files: {len(va)}")

    # Update input_time_points by probing one sample after building small ds (but we need a temp hp)
    probe_hp = hp.copy()
    # keep default input_time_points initially; will be updated after creating dataset
    tr_ds = BCI2aDataset(tr, hp=probe_hp)
    va_ds = BCI2aDataset(va, hp=probe_hp)
    tr_dl = DataLoader(tr_ds, batch_size=hp["batch_size"], shuffle=True, num_workers=0)
    va_dl = DataLoader(va_ds, batch_size=hp["batch_size"], shuffle=False, num_workers=0)

    # determine sample shape robustly
    if len(tr_ds) > 0:
        sample, _ = tr_ds[0]  # sample shape (1, C, T)
        if sample.ndim == 3:
            _, C, T = sample.shape
        elif sample.ndim == 2:
            C, T = sample.shape
        else:
            raise ValueError(f"Unexpected sample ndim={sample.ndim}")
        print(f"Input shape: Channels={C}, Time={T}")
        hp["input_time_points"] = T

        # update seq_len estimates
        pooling_size1 = hp["cnn_pooling_size1"]
        pooling_size2 = hp["cnn_pooling_size2"]
        seq_len = T
        seq_len = (seq_len + pooling_size1 - 1) // pooling_size1
        seq_len = (seq_len + pooling_size2 - 1) // pooling_size2
        print(f"CNN output sequence length: {seq_len}")

    else:
        print("Warning: Training dataset is empty. Exiting.")
        return

    # Build models and bank
    backbone = IntegratedEEGProtoV2(hp=hp, num_classes=num_cls).to(DEVICE)
    bank = ProtoBank(num_cls, hp["K"], hp["embed_dim"], hp["beta"], DEVICE)

    print(f"Model: IntegratedEEGProtoV2 with {sum(p.numel() for p in backbone.parameters() if p.requires_grad)} trainable parameters.")
    print(f"Prototype Bank: {num_cls} classes, {hp['K']} prototypes/class, {num_cls*hp['K']} total prototypes.")

    if a.mode == "train":
        bank = prototype_discovery(tr_dl, backbone, bank, {i: i for i in range(num_cls)}, hp)
        torch.save(bank.P.cpu(), "proto_bank_init_v2.pt")
        best = finetune(tr_dl, va_dl, backbone, bank, {i: i for i in range(num_cls)}, hp)
        print(f"Training finished. Best validation accuracy: {best:.4f}")

    elif a.mode == "eval":
        try:
            checkpoint = torch.load("best_integrated_proto_v2_eeg.pth", map_location=DEVICE)
            backbone.load_state_dict(checkpoint["backbone"])
            # restore bank if saved in checkpoint; else re-init
            bank = ProtoBank(num_cls, hp["K"], hp["embed_dim"], hp["beta"], DEVICE)
            if "bank" in checkpoint:
                bank.P = checkpoint["bank"].to(DEVICE)
            clf = ProtoClassifier(bank, num_cls, hp["embed_dim"]).to(DEVICE)
            if "clf" in checkpoint:
                clf.load_state_dict(checkpoint["clf"])
            test_acc = evaluate(va_dl, backbone, clf)
            print(f"Evaluation finished. Test accuracy: {test_acc:.4f}")
        except FileNotFoundError:
            print("Error: Model checkpoint 'best_integrated_proto_v2_eeg.pth' not found. Please run in 'train' mode first.")


if __name__ == "__main__":
    main()
