"""
Task 1 - Multimodal item embeddings aligned with user co-engagement.

Builds a 128-d embedding for every MicroLens item by fusing frozen text (BERT),
image (CLIP-RN50), the organizers' 128-d embedding and item tags with a small
MLP encoder trained with a symmetric InfoNCE loss on co-engaged item pairs
mined from the *training* histories only.

The encoder is trained independently of any CTR model (cascaded setting):
its frozen output simply replaces `item_emb_d128` in item_info.parquet.

Usage (from the root of the official challenge repo, data in data/MicroLens_1M_x2):
    python task1_multimodal_embeddings.py --data data/MicroLens_1M_x2 --out item_info_task1_v2.parquet
"""
import argparse

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ITEMS = 91718  # item_id 0 is padding


def l2_center(x):
    x = x - x[1:].mean(0, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def load_item_features(data_dir):
    raw = pd.read_parquet(f"{data_dir}/item_raw_feature.parquet",
                          columns=["item_id", "txt_emb_BERT", "img_emb_CLIPRN50"])
    ids = raw["item_id"].to_numpy()
    txt = np.zeros((N_ITEMS, 768), np.float32)
    img = np.zeros((N_ITEMS, 1024), np.float32)
    txt[ids] = np.stack(raw["txt_emb_BERT"].to_numpy())
    img[ids] = np.stack(raw["img_emb_CLIPRN50"].to_numpy())

    info = pd.read_parquet(f"{data_dir}/item_info.parquet")
    assert (info["item_id"].to_numpy() == np.arange(len(info))).all()
    official = np.stack(info["item_emb_d128"].to_numpy()).astype(np.float32)
    tags = np.stack(info["item_tags"].to_numpy()).astype(np.int64)

    feat = np.concatenate([l2_center(txt), l2_center(img), l2_center(official)], 1).astype(np.float32)
    feat[0] = 0
    return info, feat, tags, official


def mine_pairs(data_dir, windows=(1, 2, 3), max_pairs=50_000_000, seed=0):
    """Co-engaged pairs from training data only (no valid/test leakage)."""
    tr = pl.read_parquet(f"{data_dir}/train.parquet", columns=["user_id", "hist_seq", "item_id", "label"])
    tr = tr.with_columns(pl.col("hist_seq").cast(pl.List(pl.Int64)))

    # (a) items close to each other in a user's history
    seqs = tr.group_by("user_id").agg(pl.col("hist_seq").first()).with_row_index("u")
    ex = seqs.explode("hist_seq").filter(pl.col("hist_seq") > 0)
    a, u = ex["hist_seq"].to_numpy(), ex["u"].to_numpy()
    pairs = []
    for w in windows:
        same = u[w:] == u[:-w]
        pairs.append(np.stack([a[:-w][same], a[w:][same]], 1))

    # (b) a random history item paired with a clicked target item
    pos = tr.filter(pl.col("label") == 1).with_columns(
        pl.col("hist_seq").list.eval(pl.element().filter(pl.element() > 0)).alias("h"))
    pos = pos.filter(pl.col("h").list.len() > 0).with_columns(
        pl.col("h").list.sample(n=1, seed=seed).list.first().alias("ctx"))
    pairs.append(np.stack([pos["ctx"].to_numpy(), pos["item_id"].to_numpy()], 1))

    P = np.concatenate(pairs)
    P = P[P[:, 0] != P[:, 1]]
    if len(P) > max_pairs:
        P = P[np.random.default_rng(seed).choice(len(P), max_pairs, replace=False)]
    return P


class ItemEncoder(nn.Module):
    def __init__(self, feat, tags, n_tags, dim_out=128, hidden=768, tag_dim=64):
        super().__init__()
        self.register_buffer("X", torch.tensor(feat))
        self.register_buffer("TG", torch.tensor(tags))
        self.tag = nn.Embedding(n_tags, tag_dim, padding_idx=0)
        self.mlp = nn.Sequential(nn.Linear(feat.shape[1] + tag_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                 nn.Dropout(0.1), nn.Linear(hidden, dim_out))

    def forward(self, idx):
        t = self.TG[idx]
        m = (t > 0).float().unsqueeze(-1)
        tag_emb = (self.tag(t) * m).sum(1) / m.sum(1).clamp(min=1)
        return self.mlp(torch.cat([self.X[idx], tag_emb], -1))


def train(enc, P, epochs=5, batch=4096, tau=0.07, lr=1e-3, device="cuda"):
    PT = torch.tensor(P, device=device)
    steps = epochs * (len(PT) // batch)
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    lab = torch.arange(batch, device=device)
    for ep in range(epochs):
        enc.train()
        perm = torch.randperm(len(PT), device=device)
        tot, n = 0.0, 0
        for i in range(0, len(PT) - batch + 1, batch):
            idx = PT[perm[i:i + batch]]
            za = F.normalize(enc(idx[:, 0]), dim=-1)
            zb = F.normalize(enc(idx[:, 1]), dim=-1)
            logits = za @ zb.T / tau
            loss = (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab)) / 2
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); n += 1
        print(f"Epoch {ep + 1} - contrastive loss: {tot / n:.4f}")
    return enc


@torch.no_grad()
def export(enc, info, official, out_path, device="cuda"):
    enc.eval()
    ids = torch.arange(N_ITEMS, device=device)
    E = torch.cat([F.normalize(enc(ids[i:i + 8192]), dim=-1) for i in range(0, N_ITEMS, 8192)]).cpu().numpy()
    E[0] = 0
    E = (E * official[1:].std() / E[1:].std()).astype(np.float32)  # match the scale of the official embedding
    info = info.copy()
    info["item_emb_d128"] = list(E)
    info.to_parquet(out_path)
    print("Saved", out_path, E.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/MicroLens_1M_x2")
    ap.add_argument("--out", default="item_info_task1_v2.parquet")
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()

    torch.manual_seed(0)
    info, feat, tags, official = load_item_features(args.data)
    P = mine_pairs(args.data)
    print("Features:", feat.shape, "| pairs:", len(P))
    enc = ItemEncoder(feat, tags, n_tags=int(tags.max()) + 1).to("cuda")
    enc = train(enc, P, epochs=args.epochs)
    export(enc, info, official, args.out)
    torch.save(enc.state_dict(), "task1_encoder_v2.pt")
