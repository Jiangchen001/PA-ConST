"""Matched update budgets for the spatial network and two-task controls."""

import torch
import torch.nn.functional as F
import numpy as np
from pa_const.models.pa_predictor import PAConSTNet, build_spatial_adj, make_eps_gate

device = "cuda" if torch.cuda.is_available() else "cpu"


def tensor(a):
    return torch.as_tensor(a, device=device, dtype=torch.float32)


def pack(slides):
    return [
        (
            tensor(s["X"]),
            tensor(s["Y"]),
            build_spatial_adj(s["coords"]).to(device).to_sparse(),
        )
        for s in slides
    ]


def learn(data, e, mode, seed, steps=180):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(e)
    net = PAConSTNet(data[0][0].shape[1], n, 128).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    order = np.argsort(-e, kind="stable")
    hi, lo = order[: n // 4], order[-n // 4 :]
    group = np.zeros(n, dtype="f")
    group[order[: n // 2]] = 1
    w = tensor([1, 1])
    gate = make_eps_gate(
        e, "hybrid_stop", {"gate25": 0.25, "gate75": 0.75}.get(mode, 0.5), 0.5
    )
    if mode == "shuffle":
        gate = rng.permutation(gate)
    elif mode == "random":
        gate = rng.permutation(group)
    elif mode.startswith("Q4"):
        gate = np.zeros(n, "f")
        gate[hi] = 1
        if mode == "Q4low":
            gate[lo] = 1
        if mode == "Q4random":
            gate[rng.choice(order[n // 4 :], n // 4, replace=False)] = 1
    elif mode in ("uniform", "PCGrad", "GradNorm", "NLL"):
        gate = np.ones(n, "f")
    gate = tensor(gate)
    group = tensor(group)
    hi, lo = [torch.tensor(a.copy(), device=device) for a in (hi, lo)]
    params = list(net.encoder.parameters())
    diag = []
    # Identical slide schedules across all comparisons
    seq = np.concatenate(
        [
            np.random.default_rng(seed + i).permutation(len(data))
            for i in range(steps // len(data) + 1)
        ]
    )
    for j, idx in enumerate(seq[:steps]):
        x, y, a = data[idx]
        y = y[:, :n]
        opt.zero_grad(set_to_none=True)
        p, z = net(x, a, None if mode == "weighted" else gate)
        err = (p - y).square()
        logv = net.predict_aleatoric_logvar(z)
        ale = 0.5 * (logv + err.detach() * torch.exp(-logv)).mean()
        loss = err.mean()
        if mode == "weighted":
            loss = (err * gate).mean()
        if mode == "NLL":
            loss = 0.5 * (logv + err * torch.exp(-logv)).mean()
        if mode == "uniform" and j % 10 == 0:
            grad = [
                torch.cat(
                    [
                        g.flatten()
                        for g in torch.autograd.grad(
                            err[:, k].mean(), params, retain_graph=True
                        )
                    ]
                )
                for k in (hi, lo)
            ]
            diag.append((j, int(idx), F.cosine_similarity(*grad, dim=0).item()))
        if mode in ("PCGrad", "GradNorm"):
            tasks = torch.stack([(err * m).mean() * 2 for m in (group, 1 - group)])
            grads = [torch.autograd.grad(v, params, retain_graph=True) for v in tasks]
            u, v = [torch.cat([g.flatten() for g in gs]) for gs in grads]
            norm = torch.stack([u.norm(), v.norm()]).clamp_min(1e-10)
            if mode == "GradNorm":
                if not j:
                    init = tasks.detach().clamp_min(1e-8)
                rate = tasks.detach() / init
                target = (w * norm).mean() * (rate / rate.mean()).pow(1.5)
                loss = (tasks * w.clone()).mean()
                w = (w - 0.025 * norm * torch.sign(w * norm - target)).clamp_min(0.01)
                w = 2 * w / w.sum()
            else:
                dot = (u @ v).clamp_max(0)
                coef = 1 - dot / norm.square()
        (loss + (0.25 * ale if mode != "NLL" else 0)).backward()
        if mode == "PCGrad":
            for par, g, h in zip(params, *grads):
                par.grad = (coef[0] * g + coef[1] * h) * 0.5
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        lr.step()
    return net.eval(), diag


@torch.no_grad()
def infer(net, data, mc=False):
    net.train(mc)
    pred = []
    for x, _, a in data:
        p, z = net(x, a)
        pred.append(
            (
                p.cpu().numpy(),
                (0.5 * net.predict_aleatoric_logvar(z)).exp().cpu().numpy(),
            )
        )
    net.eval()
    return tuple(np.concatenate(t) for t in zip(*pred))
