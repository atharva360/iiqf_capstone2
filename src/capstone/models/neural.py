"""Phase E: neural networks on the frozen compact feature set, same UP/DOWN task.

- make_sequences: builds LSTM windows INSIDE one split only, so windows never cross splits.
- train_torch_mlp / train_torch_lstm: PyTorch, early stopping on chronological validation loss.
- sklearn_mlp_fallback: used only if torch is missing (no early stopping: sklearn's would
  use a RANDOM validation split, which breaks time order).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_sequences(split_df: pd.DataFrame, feature_cols, seq_len=30):
    """split_df: ONE split (train OR val OR test), date-ordered. Returns X[n,seq,f], y[n], meta.
    First seq_len-1 rows of each ticker are lost on purpose (no peeking across the boundary)."""
    X, y, meta = [], [], []
    for t, g in split_df.groupby("Ticker", sort=False):
        g = g.sort_index()
        arr, tgt = g[feature_cols].to_numpy(dtype=float), g["target"].to_numpy(dtype=float)
        for i in range(seq_len - 1, len(g)):
            X.append(arr[i - seq_len + 1: i + 1]); y.append(tgt[i]); meta.append((g.index[i], t))
    return (np.array(X), np.array(y),
            pd.DataFrame(meta, columns=["Date", "Ticker"]).set_index("Date"))


def _fit_scaler(X_train):
    mu = np.nanmean(X_train.reshape(-1, X_train.shape[-1]), axis=0)
    sd = np.nanstd(X_train.reshape(-1, X_train.shape[-1]), axis=0)
    sd[sd == 0] = 1.0
    return mu, sd


def _apply(X, mu, sd):
    return np.nan_to_num((X - mu) / sd)


def sklearn_mlp_fallback(train, test, feature_cols, hidden=(32, 16), l2=1e-4, seed=42):
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(train[feature_cols])
    clf = MLPClassifier(hidden_layer_sizes=hidden, alpha=l2, max_iter=200, random_state=seed,
                        early_stopping=False)
    clf.fit(sc.transform(train[feature_cols]), train["target"].astype(int))
    p = clf.predict_proba(sc.transform(test[feature_cols]))[:, 1]
    return p, {"backend": "sklearn-MLP (fallback, no early stopping)", "hidden": list(hidden), "l2": l2}


def _torch_train(model, Xtr, ytr, Xva, yva, cfg, seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["l2"])
    loss_fn = nn.BCEWithLogitsLoss()
    Xtr, ytr = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    Xva, yva = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)
    best, best_state, wait, hist = np.inf, None, 0, []
    bs = cfg["batch_size"]
    for epoch in range(cfg["max_epochs"]):
        model.train()
        idx = torch.arange(len(Xtr))               # keep order: no shuffle of time index across batches
        perm = idx[torch.randperm(len(idx))] if cfg.get("shuffle_batches", True) else idx
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss_fn(model(Xtr[b]).squeeze(-1), ytr[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xva).squeeze(-1), yva).item()
        hist.append(vl)
        if vl < best - 1e-5:
            best, wait = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return {"epochs_run": len(hist), "best_val_loss": best, "val_loss_curve": hist}


def train_torch_mlp(train, val, test, feature_cols, cfg, seed=42):
    import torch
    from torch import nn
    mu, sd = _fit_scaler(train[feature_cols].to_numpy(float)[:, None, :])
    f = lambda d: _apply(d[feature_cols].to_numpy(float), mu, sd)
    layers, d_in = [], len(feature_cols)
    for h in cfg["hidden"]:
        layers += [nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(cfg["dropout"])]
        d_in = h
    model = nn.Sequential(*layers, nn.Linear(d_in, 1))
    info = _torch_train(model, f(train), train["target"].to_numpy(float),
                        f(val), val["target"].to_numpy(float), cfg, seed)
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(f(test), dtype=torch.float32)).squeeze(-1)).numpy()
    return p, {"backend": "torch-MLP", **{k: cfg[k] for k in ("hidden", "dropout", "l2", "lr", "batch_size")}, **info}


def train_torch_lstm(train, val, test, feature_cols, cfg, seed=42):
    import torch
    from torch import nn
    L = cfg["seq_len"]
    Xtr, ytr, _ = make_sequences(train, feature_cols, L)
    Xva, yva, _ = make_sequences(val, feature_cols, L)
    Xte, yte, meta = make_sequences(test, feature_cols, L)
    mu, sd = _fit_scaler(Xtr)

    class Net(nn.Module):
        def __init__(self, d, h=32):
            super().__init__()
            self.lstm = nn.LSTM(d, h, batch_first=True)
            self.drop = nn.Dropout(cfg["dropout"])
            self.out = nn.Linear(h, 1)

        def forward(self, x):
            o, _ = self.lstm(x)
            return self.out(self.drop(o[:, -1, :]))

    model = Net(len(feature_cols))
    info = _torch_train(model, _apply(Xtr, mu, sd), ytr, _apply(Xva, mu, sd), yva, cfg, seed)
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(_apply(Xte, mu, sd), dtype=torch.float32)).squeeze(-1)).numpy()
    return p, yte, meta, {"backend": "torch-LSTM", "seq_len": L, "dropout": cfg["dropout"],
                          "l2": cfg["l2"], "lr": cfg["lr"], "batch_size": cfg["batch_size"], **info}


def train_neural(train, val, test, feature_cols, cfg, seed=42):
    """MLP with torch if available, else sklearn fallback. Returns (proba aligned to test rows, info)."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return sklearn_mlp_fallback(train, test, feature_cols, tuple(cfg["hidden"]), cfg["l2"], seed)
    return train_torch_mlp(train, val, test, feature_cols, cfg, seed)
