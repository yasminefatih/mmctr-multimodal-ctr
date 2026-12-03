"""
Task 1 v3 - Multimodal item embeddings learned from content AND user interactions.

Respects the challenge rules (cascaded Tasks 1 & 2):
  * only the provided dataset (BERT, CLIP, official embedding, tags, train interactions);
  * the embedding model is trained SEPARATELY from the CTR model (no end-to-end training);
  * output = one frozen 128-d vector per item, which replaces `item_emb_d128`.

Compared with v2 (contrastive only), the encoder now:
  1. adds a learned item-ID embedding (collaborative signal), with ID-dropout so that the
     content path keeps working for rare items;
  2. is trained with TWO objectives:
       - symmetric InfoNCE on co-engaged item pairs (as in v2);
       - a click objective on the TRAIN impressions: a light user tower (mean of the
         encoded recent history) scores the candidate item, BCE on the train label.
     The user tower and the scoring head are thrown away; only the item vectors are kept.
Valid labels are used only to REPORT an AUC, never for training.
"""
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ITEMS = 91718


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


def mine_pairs(tr, windows=(1, 2, 3), seed=0):
    """Co-engaged pairs from the TRAIN data only."""
    seqs = tr.group_by("user_id").agg(pl.col("hist_seq").first()).with_row_index("u")
    ex = seqs.explode("hist_seq").filter(pl.col("hist_seq") > 0)
    a, u = ex["hist_seq"].to_numpy(), ex["u"].to_numpy()
    pairs = []
    for w in windows:
        same = u[w:] == u[:-w]
        pairs.append(np.stack([a[:-w][same], a[w:][same]], 1))
    pos = tr.filter(pl.col("label") == 1).with_columns(
        pl.col("hist_seq").list.eval(pl.element().filter(pl.element() > 0)).alias("h"))
    pos = pos.filter(pl.col("h").list.len() > 0).with_columns(
        pl.col("h").list.sample(n=1, seed=seed).list.first().alias("ctx"))
    pairs.append(np.stack([pos["ctx"].to_numpy(), pos["item_id"].to_numpy()], 1))
    P = np.concatenate(pairs)
    return P[P[:, 0] != P[:, 1]]


def impressions(df, L=20):
    """Last L history items (right-aligned, 0 = padding), candidate item, label."""
    H = np.stack(df["hist_seq"].to_numpy())[:, -L:].astype(np.int64)
    return H, df["item_id"].to_numpy().astype(np.int64), df["label"].to_numpy().astype(np.float32)


class ItemEncoderV3(nn.Module):
    def __init__(self, feat, tags, n_tags, dim_out=128, hidden=768, tag_dim=64, id_dim=64, id_drop=0.3):
        super().__init__()
        self.register_buffer("X", torch.tensor(feat))
        self.register_buffer("TG", torch.tensor(tags))
        self.tag = nn.Embedding(n_tags, tag_dim, padding_idx=0)
        self.iid = nn.Embedding(N_ITEMS, id_dim, padding_idx=0)
        nn.init.normal_(self.iid.weight, std=0.01)
        self.id_drop = id_drop
        self.mlp = nn.Sequential(nn.Linear(feat.shape[1] + tag_dim + id_dim, hidden), nn.LayerNorm(hidden),
                                 nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, dim_out))

    def forward(self, idx):
        t = self.TG[idx]
        m = (t > 0).float().unsqueeze(-1)
        tag_emb = (self.tag(t) * m).sum(1) / m.sum(1).clamp(min=1)
        e_id = self.iid(idx)
        if self.training and self.id_drop > 0:     # ID-dropout: the content path must also work alone
            keep = (torch.rand(idx.shape, device=idx.device) > self.id_drop).float().unsqueeze(-1)
            e_id = e_id * keep
        return self.mlp(torch.cat([self.X[idx], tag_emb, e_id], -1))


class ClickHead(nn.Module):
    """Light user tower + scorer, used ONLY to train the item embeddings (discarded afterwards)."""
    def __init__(self, d=128):
        super().__init__()
        self.user = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.w_item = nn.Linear(d, 1)              # lets the item vector carry its own click propensity
        self.scale = nn.Parameter(torch.tensor(5.0))

    def forward(self, z_hist, mask, z_item):
        u = (z_hist * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        u = F.normalize(self.user(u), dim=-1)
        return self.scale * (u * F.normalize(z_item, dim=-1)).sum(-1) + self.w_item(z_item).squeeze(-1)


def encode_impressions(enc, H, items):
    B, L = H.shape
    z = enc(torch.cat([H.reshape(-1), items]))
    return z[:B * L].view(B, L, -1), (H > 0).float(), z[B * L:]


def train(enc, head, P, imp, epochs=3, batch=4096, imp_batch=2048, tau=0.07, lam=1.0, lr=1e-3,
          device="cuda", valid=None):
    PT = torch.tensor(P, device=device)
    H, I, Y = (torch.tensor(a, device=device) for a in imp)
    steps = epochs * (len(PT) // batch)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    lab = torch.arange(batch, device=device)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    for ep in range(epochs):
        enc.train(); head.train()
        perm = torch.randperm(len(PT), device=device)
        tc = tk = 0.0; n = 0
        for i in range(0, len(PT) - batch + 1, batch):
            with torch.autocast("cuda", enabled=amp):
                idx = PT[perm[i:i + batch]]
                za = F.normalize(enc(idx[:, 0]), dim=-1)
                zb = F.normalize(enc(idx[:, 1]), dim=-1)
                logits = (za @ zb.T).float() / tau
                l_con = (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab)) / 2
                j = torch.randint(0, len(I), (imp_batch,), device=device)
                zh, m, zi = encode_impressions(enc, H[j], I[j])
                l_clk = F.binary_cross_entropy_with_logits(head(zh.float(), m, zi.float()), Y[j])
                loss = l_con + lam * l_clk
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tc += l_con.item(); tk += l_clk.item(); n += 1
        msg = f"Epoch {ep + 1} - InfoNCE {tc / max(n, 1):.4f} | click BCE {tk / max(n, 1):.4f}"
        if valid is not None:
            msg += f" | AUC valid (tête de clic, diagnostic) {evaluate(enc, head, valid, device):.4f}"
        print(msg, flush=True)
    return enc


@torch.no_grad()
def evaluate(enc, head, imp, device, bs=8192):
    from sklearn.metrics import roc_auc_score
    enc.eval(); head.eval()
    H, I, Y = imp
    out = []
    for i in range(0, len(I), bs):
        h = torch.tensor(H[i:i + bs], device=device); it = torch.tensor(I[i:i + bs], device=device)
        zh, m, zi = encode_impressions(enc, h, it)
        out.append(head(zh, m, zi).float().cpu().numpy())
    enc.train(); head.train()
    return roc_auc_score(Y, np.concatenate(out))


@torch.no_grad()
def export(enc, info, official, out_path, device="cuda"):
    enc.eval()
    ids = torch.arange(N_ITEMS, device=device)
    E = torch.cat([F.normalize(enc(ids[i:i + 8192]).float(), dim=-1) for i in range(0, N_ITEMS, 8192)]).cpu().numpy()
    E[0] = 0
    E = (E * official[1:].std() / E[1:].std()).astype(np.float32)
    info = info.copy()
    info["item_emb_d128"] = list(E)
    info.to_parquet(out_path)
    print("Saved", out_path, E.shape)


def run(data_dir, out_path, epochs=3, device="cuda", max_valid=200_000):
    torch.manual_seed(0); np.random.seed(0)
    info, feat, tags, official = load_item_features(data_dir)
    cols = ["user_id", "hist_seq", "item_id", "label"]
    tr = pl.read_parquet(f"{data_dir}/train.parquet", columns=cols).with_columns(pl.col("hist_seq").cast(pl.List(pl.Int64)))
    va = pl.read_parquet(f"{data_dir}/valid.parquet", columns=cols).with_columns(pl.col("hist_seq").cast(pl.List(pl.Int64)))
    P = mine_pairs(tr)
    imp = impressions(tr)
    val = impressions(va.head(max_valid))
    print("Features:", feat.shape, "| pairs:", len(P), "| train impressions:", len(imp[1]), flush=True)
    enc = ItemEncoderV3(feat, tags, n_tags=int(tags.max()) + 1).to(device)
    head = ClickHead().to(device)
    enc = train(enc, head, P, imp, epochs=epochs, device=device, valid=val)
    export(enc, info, official, out_path, device=device)
    torch.save(enc.state_dict(), out_path.replace(".parquet", "_encoder.pt"))
    return out_path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/MicroLens_1M_x2")
    ap.add_argument("--out", default="item_info_task1_v3.parquet")
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    run(a.data, a.out, a.epochs)
