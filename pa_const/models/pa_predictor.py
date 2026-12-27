"""Module A: Predictability-Aware Gradient-Gated Virtual ST Models + Baselines.

Key mathematical mechanism (Straight-Through Gradient Gating):
Let ``z_i = f_shared(h_i, N_spatial(i))`` be the shared visual-spatial representation,
and let ``alpha_g in [0, 1]`` be gene ``g``'s predictability gate computed strictly
from training-fold EPS. In the forward pass:
    z_{i,g}^gated = alpha_g * z_i + (1 - alpha_g) * sg(z_i) == z_i  (exact identity!)
In the backward pass:
    - Gene head ``W_g`` receives 100% full gradient for every gene ``g``.
    - Shared backbone ``f_shared`` receives gradient scaled strictly by ``alpha_g``,
      attenuating selected contributions without assuming that interference is universal.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors


def build_spatial_adj(coords: np.ndarray, k: int = 6) -> torch.Tensor:
    """Build row-normalized symmetric spatial k-NN adjacency matrix (dense or sparse)."""
    n = len(coords)
    k_eff = min(k, max(1, n - 1))
    nn_model = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(coords)
    dists, indices = nn_model.kneighbors(coords)
    sigma = float(np.median(dists[:, 1:])) + 1e-6

    rows = np.repeat(np.arange(n), k_eff + 1)
    cols = indices.ravel()
    w = np.exp(-((dists.ravel() / sigma) ** 2))

    # Row-normalize
    adj = np.zeros((n, n), dtype=np.float32)
    adj[rows, cols] = w
    adj = 0.5 * (adj + adj.T)
    adj /= np.maximum(adj.sum(axis=1, keepdims=True), 1e-8)
    return torch.from_numpy(adj)


class SharedSpatialEncoder(nn.Module):
    """Shared visual-spatial adapter supporting MLP or lightweight Spatial Graph Attention."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        use_spatial: bool = True,
    ) -> None:
        super().__init__()
        self.use_spatial = use_spatial
        self.norm_in = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if use_spatial:
            self.spatial_lin = nn.Linear(hidden_dim, hidden_dim)
            self.spatial_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid(),
            )
            self.norm_out = nn.LayerNorm(hidden_dim)
        self.mlp_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        h = self.proj(self.norm_in(x))
        if self.use_spatial and adj is not None:
            nbr = adj @ self.spatial_lin(h)
            g = self.spatial_gate(torch.cat([h, nbr], dim=-1))
            h = self.norm_out(h + g * nbr)
        return h + 0.5 * self.mlp_out(h)


class PAConSTNet(nn.Module):
    """Predictability-Aware Gradient-Gated network for H&E-to-ST prediction."""

    def __init__(
        self,
        in_dim: int,
        n_genes: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        use_spatial: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = SharedSpatialEncoder(in_dim, hidden_dim, dropout, use_spatial)
        self.head = nn.Linear(hidden_dim, n_genes)
        # Detached heteroscedastic aleatoric head (zero gradient interference on shared encoder)
        self.aleatoric_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_genes),
        )

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor | None = None,
        grad_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x, adj)
        if grad_gate is None or not self.training:
            pred = self.head(z)
            return pred, z

        # Exact straight-through per-gene gradient scaling into shared encoder `z`:
        # pred = (z @ W^T + b) in forward;
        # d(pred_g)/d(z) = grad_gate[g] * W_g, while d(pred_g)/d(W_g) = z (unscaled!).
        w = self.head.weight  # (G, D)
        b = self.head.bias    # (G,)
        pred_live = F.linear(z, w, b)
        pred_det = F.linear(z.detach(), w, b)
        gate = grad_gate.view(1, -1)
        pred = gate * pred_live + (1.0 - gate) * pred_det
        return pred, z

    def predict_aleatoric_logvar(self, z: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.aleatoric_head(z.detach()), min=-4.0, max=4.0)


def make_eps_gate(
    eps_scores: np.ndarray,
    mode: str = "hard_stop",
    quantile_cutoff: float = 0.5,
    temperature: float = 0.15,
) -> np.ndarray:
    """Construct per-gene gradient gate alpha_g in [0, 1] from training-fold EPS."""
    eps = np.nan_to_num(np.asarray(eps_scores, dtype=np.float64), nan=0.0)
    if mode == "uniform":
        return np.ones_like(eps, dtype=np.float32)

    tau = float(np.quantile(eps, quantile_cutoff))
    if mode == "hard_stop":
        gate = (eps >= tau).astype(np.float32)
        if gate.sum() == 0:
            gate[:] = 1.0
        return gate

    if mode == "smooth_sigmoid":
        std = float(np.std(eps)) + 1e-6
        z = (eps - tau) / (temperature * std)
        gate = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
        return gate.astype(np.float32)

    if mode == "hybrid_stop":
        # Zero gradient for bottom quantile_cutoff genes; smooth EPS weight above cutoff
        std = float(np.std(eps)) + 1e-6
        z = (eps - tau) / (max(temperature, 0.25) * std)
        smooth = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
        gate = np.where(eps >= tau, smooth, 0.0)
        if gate.max() > 0:
            gate = gate / gate.max()
        return gate.astype(np.float32)

    raise ValueError(f"Unknown gate mode: {mode}")


def compute_gradient_conflict(
    model: PAConSTNet,
    x: torch.Tensor,
    y: torch.Tensor,
    adj: torch.Tensor | None,
    high_mask: torch.Tensor,
    low_mask: torch.Tensor,
) -> float:
    """Measure cosine similarity between shared-encoder gradients of high- vs low-EPS genes."""
    model.zero_grad(set_to_none=True)
    z = model.encoder(x, adj)
    pred = model.head(z)

    shared_params = [p for p in model.encoder.parameters() if p.requires_grad]

    loss_high = F.mse_loss(pred[:, high_mask], y[:, high_mask])
    g_high = torch.autograd.grad(loss_high, shared_params, retain_graph=True)
    v_high = torch.cat([g.reshape(-1) for g in g_high])

    loss_low = F.mse_loss(pred[:, low_mask], y[:, low_mask])
    g_low = torch.autograd.grad(loss_low, shared_params, retain_graph=False)
    v_low = torch.cat([g.reshape(-1) for g in g_low])

    cos = F.cosine_similarity(v_high.unsqueeze(0), v_low.unsqueeze(0)).item()
    return float(cos)


class PAConSTPredictor:
    """End-to-end trainer for PA-ConST (Module A) and ablated variants."""

    def __init__(
        self,
        in_dim: int,
        n_genes: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        use_spatial: bool = True,
        gate_mode: str = "hybrid_stop",
        quantile_cutoff: float = 0.4,
        temperature: float = 0.5,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 80,
        seed: int = 42,
        device: str = "cuda",
    ) -> None:
        self.cfg = dict(
            in_dim=in_dim,
            n_genes=n_genes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            use_spatial=use_spatial,
            gate_mode=gate_mode,
            quantile_cutoff=quantile_cutoff,
            temperature=temperature,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            seed=seed,
        )
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.model = PAConSTNet(in_dim, n_genes, hidden_dim, dropout, use_spatial).to(self.device)
        self.grad_conflicts_: list[float] = []
        self.grad_gate_: np.ndarray | None = None

    def fit(
        self,
        slides_data: list[dict],
        train_eps: np.ndarray,
        track_conflict: bool = False,
    ) -> "PAConSTPredictor":
        """Fit on slide list where each item has keys ``X``, ``Y``, ``coords``."""
        gate_np = make_eps_gate(
            train_eps,
            mode=self.cfg["gate_mode"],
            quantile_cutoff=self.cfg["quantile_cutoff"],
            temperature=self.cfg["temperature"],
        )
        self.grad_gate_ = gate_np
        gate_t = torch.from_numpy(gate_np).to(self.device)

        q25, q75 = np.quantile(train_eps, [0.25, 0.75])
        low_mask = torch.from_numpy(train_eps <= q25).to(self.device)
        high_mask = torch.from_numpy(train_eps >= q75).to(self.device)

        gpu_slides = []
        for s in slides_data:
            X = torch.from_numpy(s["X"].astype(np.float32)).to(self.device)
            Y = torch.from_numpy(s["Y"].astype(np.float32)).to(self.device)
            adj = build_spatial_adj(s["coords"]).to(self.device) if self.cfg["use_spatial"] else None
            gpu_slides.append((X, Y, adj))

        opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg["lr"],
            weight_decay=self.cfg["weight_decay"],
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.cfg["epochs"])

        self.grad_conflicts_ = []
        for ep in range(self.cfg["epochs"]):
            self.model.train()
            order = np.random.permutation(len(gpu_slides))
            for idx in order:
                X, Y, adj = gpu_slides[idx]
                opt.zero_grad(set_to_none=True)
                pred, z = self.model(X, adj, grad_gate=gate_t)
                loss_mse = F.mse_loss(pred, Y)
                logvar = self.model.predict_aleatoric_logvar(z)
                loss_ale = 0.5 * (torch.exp(-logvar) * (Y - pred.detach()) ** 2 + logvar).mean()
                loss = loss_mse + 0.25 * loss_ale
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                opt.step()
            sched.step()

            if track_conflict and (ep % 5 == 0 or ep == self.cfg["epochs"] - 1):
                self.model.train()
                X0, Y0, adj0 = gpu_slides[0]
                c = compute_gradient_conflict(self.model, X0, Y0, adj0, high_mask, low_mask)
                self.grad_conflicts_.append(c)

        return self

    @torch.no_grad()
    def predict(self, slide: dict) -> np.ndarray:
        self.model.eval()
        X = torch.from_numpy(slide["X"].astype(np.float32)).to(self.device)
        adj = build_spatial_adj(slide["coords"]).to(self.device) if self.cfg["use_spatial"] else None
        pred, _ = self.model(X, adj, grad_gate=None)
        return pred.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def predict_with_aleatoric(self, slide: dict) -> tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        X = torch.from_numpy(slide["X"].astype(np.float32)).to(self.device)
        adj = build_spatial_adj(slide["coords"]).to(self.device) if self.cfg["use_spatial"] else None
        pred, z = self.model(X, adj, grad_gate=None)
        std = torch.exp(0.5 * self.model.predict_aleatoric_logvar(z))
        return pred.cpu().numpy().astype(np.float32), std.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def predict_mc_dropout(self, slide: dict, n_samples: int = 20) -> tuple[np.ndarray, np.ndarray]:
        """MC Dropout baseline: returns (mean, std) across stochastic forward passes."""
        self.model.train()  # enable dropout
        X = torch.from_numpy(slide["X"].astype(np.float32)).to(self.device)
        adj = build_spatial_adj(slide["coords"]).to(self.device) if self.cfg["use_spatial"] else None
        preds = []
        for _ in range(n_samples):
            p, _ = self.model(X, adj, grad_gate=None)
            preds.append(p.cpu().numpy())
        arr = np.stack(preds, axis=0)
        self.model.eval()
        return arr.mean(axis=0).astype(np.float32), arr.std(axis=0).astype(np.float32)


class GaussianNLLPredictor:
    """Heteroscedastic Gaussian NLL uncertainty baseline (Rätsch Lab 2026 baseline)."""

    def __init__(
        self,
        in_dim: int,
        n_genes: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        use_spatial: bool = True,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 80,
        seed: int = 42,
        device: str = "cuda",
    ) -> None:
        self.use_spatial = use_spatial
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.encoder = SharedSpatialEncoder(in_dim, hidden_dim, dropout, use_spatial).to(self.device)
        self.mu_head = nn.Linear(hidden_dim, n_genes).to(self.device)
        self.logvar_head = nn.Linear(hidden_dim, n_genes).to(self.device)

    def fit(self, slides_data: list[dict]) -> "GaussianNLLPredictor":
        gpu_slides = [
            (
                torch.from_numpy(s["X"].astype(np.float32)).to(self.device),
                torch.from_numpy(s["Y"].astype(np.float32)).to(self.device),
                build_spatial_adj(s["coords"]).to(self.device) if self.use_spatial else None,
            )
            for s in slides_data
        ]
        params = list(self.encoder.parameters()) + list(self.mu_head.parameters()) + list(self.logvar_head.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        for _ in range(self.epochs):
            self.encoder.train()
            self.mu_head.train()
            self.logvar_head.train()
            for idx in np.random.permutation(len(gpu_slides)):
                X, Y, adj = gpu_slides[idx]
                opt.zero_grad(set_to_none=True)
                z = self.encoder(X, adj)
                mu = self.mu_head(z)
                logvar = torch.clamp(self.logvar_head(z), min=-4.0, max=4.0)
                loss = 0.5 * (torch.exp(-logvar) * (Y - mu) ** 2 + logvar).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
            sched.step()
        return self

    @torch.no_grad()
    def predict_with_std(self, slide: dict) -> tuple[np.ndarray, np.ndarray]:
        self.encoder.eval()
        self.mu_head.eval()
        self.logvar_head.eval()
        X = torch.from_numpy(slide["X"].astype(np.float32)).to(self.device)
        adj = build_spatial_adj(slide["coords"]).to(self.device) if self.use_spatial else None
        z = self.encoder(X, adj)
        mu = self.mu_head(z)
        std = torch.exp(0.5 * torch.clamp(self.logvar_head(z), min=-4.0, max=4.0))
        return mu.cpu().numpy().astype(np.float32), std.cpu().numpy().astype(np.float32)


class RidgePredictor:
    """Fast multi-output Ridge regression baseline (HEST-Benchmark strong linear baseline)."""

    def __init__(self, alpha: float = 100.0) -> None:
        self.model = Ridge(alpha=alpha)

    def fit(self, slides_data: list[dict]) -> "RidgePredictor":
        X = np.concatenate([s["X"] for s in slides_data], axis=0)
        Y = np.concatenate([s["Y"] for s in slides_data], axis=0)
        self.model.fit(X, Y)
        return self

    def predict(self, slide: dict) -> np.ndarray:
        return self.model.predict(slide["X"]).astype(np.float32)
