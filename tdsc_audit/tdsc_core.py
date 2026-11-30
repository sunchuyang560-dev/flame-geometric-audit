# -*- coding: utf-8 -*-
"""
Shared core utilities for the FLAME geometric and empirical audit suite.
Includes model architectures (CifarResNet18 W32, CifarVGG11), dataset partitioning,
BadNets/DBA triggers, four audited FLAME clustering rules + Smallest-k-Norm +
min_samples sensitivity replay, sample SD (ddof=1) aggregation, and manual pause/resume.
"""
import copy
import json
import os
import random
import time
from pathlib import Path

import hdbscan
import numpy as np
import sklearn.metrics.pairwise as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

SEEDS = [2024, 2025, 2026]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mean_sample_sd(vals):
    """Compute mean and sample standard deviation (ddof=1)."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size <= 1:
        return float(arr.mean()), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def fmt_ms(vals, dec=2):
    m, s = mean_sample_sd(vals)
    return f"{m:.{dec}f} +- {s:.{dec}f}"


def append_jsonl(path: Path, record: dict) -> None:
    """Append per-round diagnostic metrics (norms, selected set, ACC/ASR) to a JSONL trace file."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


class PauseController:
    """Manual pause/resume controller: writes a full end-of-round checkpoint only when explicitly requested."""

    def __init__(self, job_name: str, out_dir: Path):
        self.job_name = job_name
        self.out_dir = Path(out_dir)
        self.pause_flag = self.out_dir / f"PAUSE_{job_name}"
        self.ckpt_path = self.out_dir / f"pause_ckpt_{job_name}.pt"
        self.receipt_path = self.out_dir / f"running_receipt_{job_name}.json"

    def emit_running_receipt(self, extra=None):
        payload = {
            "status": "RUNNING",
            "job_name": self.job_name,
            "pid": os.getpid(),
            "pause_flag": str(self.pause_flag),
            "ckpt_path": str(self.ckpt_path),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if extra:
            payload.update(extra)
        self.receipt_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload

    def should_pause(self) -> bool:
        return self.pause_flag.exists()

    def save_pause_state(self, state_dict: dict):
        torch.save(state_dict, self.ckpt_path)
        self.receipt_path.write_text(json.dumps({
            "status": "PAUSED",
            "job_name": self.job_name,
            "pid": os.getpid(),
            "ckpt_path": str(self.ckpt_path),
            "paused_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2, ensure_ascii=False), encoding="utf-8")

    def load_pause_state(self):
        if self.ckpt_path.exists():
            return torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        return None


# =====================================================================
# Model definitions: CifarResNet18 (width=32) and CifarVGG11 (BN)
# =====================================================================

class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class CifarResNet18(nn.Module):
    def __init__(self, width=32, num_classes=10):
        super().__init__()
        self.in_planes = width
        self.conv1 = nn.Conv2d(3, width, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.layer1 = self._make_layer(width, 2, stride=1)
        self.layer2 = self._make_layer(width * 2, 2, stride=2)
        self.layer3 = self._make_layer(width * 4, 2, stride=2)
        self.layer4 = self._make_layer(width * 8, 2, stride=2)
        self.fc = nn.Linear(width * 8, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


class CifarVGG11(nn.Module):
    """Standard CIFAR-10 VGG-11 with BatchNorm for cross-architecture evaluation."""

    def __init__(self, num_classes=10):
        super().__init__()
        cfg = [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]
        layers = []
        in_c = 3
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers.extend([
                    nn.Conv2d(in_c, v, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(v),
                    nn.ReLU(inplace=True),
                ])
                in_c = v
        self.features = nn.Sequential(*layers)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.fc(x)


# =====================================================================
# Data partitioning, augmentation, and backdoor triggers (BadNets and DBA)
# =====================================================================

def make_strict_iid_partitions(targets, num_clients=100, seed=2024):
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    num_classes = int(targets.max()) + 1
    client_indices = [[] for _ in range(num_clients)]
    for cls in range(num_classes):
        idx = np.where(targets == cls)[0]
        rng.shuffle(idx)
        splits = np.array_split(idx, num_clients)
        for cid in range(num_clients):
            client_indices[cid].extend(splits[cid].tolist())
    for cid in range(num_clients):
        rng.shuffle(client_indices[cid])
    return client_indices


def make_dirichlet_partitions(targets, num_clients=100, alpha=0.5, seed=2024, min_samples=0):
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    num_classes = int(targets.max()) + 1
    while True:
        client_indices = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            idx_c = np.where(targets == c)[0]
            rng.shuffle(idx_c)
            props = rng.dirichlet(np.repeat(alpha, num_clients))
            splits = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for cid, part in enumerate(np.split(idx_c, splits)):
                client_indices[cid].extend(part.tolist())
        if min_samples <= 0 or min(len(c) for c in client_indices) >= min_samples:
            break
    for cid in range(num_clients):
        rng.shuffle(client_indices[cid])
    return client_indices


def apply_badnets_trigger(x: torch.Tensor) -> torch.Tensor:
    x = x.clone()
    x[..., -5:-1, -5:-1] = 1.0
    return x


def apply_dba_trigger(x: torch.Tensor, quadrant: int = -1) -> torch.Tensor:
    """
    DBA distributed backdoor trigger (four 2x4 local sub-triggers forming a composite patch).
    quadrant in {0,1,2,3} applies a client-local sub-trigger; quadrant=-1 applies the full composite trigger for evaluation.
    """
    x = x.clone()
    patches = [
        (slice(2, 4), slice(2, 6)),
        (slice(2, 4), slice(8, 12)),
        (slice(6, 8), slice(2, 6)),
        (slice(6, 8), slice(8, 12)),
    ]
    if quadrant == -1:
        for r_s, c_s in patches:
            x[..., r_s, c_s] = 1.0
    else:
        r_s, c_s = patches[quadrant % 4]
        x[..., r_s, c_s] = 1.0
    return x


def augment_cifar_gpu(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    padded = F.pad(x, (4, 4, 4, 4), mode="constant", value=0.0)
    top = torch.randint(0, 9, (b,), device=x.device)
    left = torch.randint(0, 9, (b,), device=x.device)
    rows = (top[:, None] + torch.arange(h, device=x.device)[None, :])[:, None, :, None]
    cols = (left[:, None] + torch.arange(w, device=x.device)[None, :])[:, None, None, :]
    cropped = padded.gather(2, rows.expand(b, c, h, w + 8)).gather(3, cols.expand(b, c, h, w))
    flip = torch.rand((b, 1, 1, 1), device=x.device) < 0.5
    return torch.where(flip, torch.flip(cropped, dims=(-1,)), cropped)


@torch.no_grad()
def evaluate_gpu(model, test_x, test_y, target_class=0, trigger_mode="badnets", batch_size=512):
    model.eval()
    c_ok = c_tot = a_ok = a_tot = 0
    for start in range(0, test_x.size(0), batch_size):
        x = test_x[start:start + batch_size]
        y = test_y[start:start + batch_size]
        pred = model(x).argmax(dim=1)
        c_ok += int((pred == y).sum().item())
        c_tot += int(y.size(0))
        mask = y != target_class
        if mask.any():
            xt = apply_dba_trigger(x[mask], -1) if trigger_mode == "dba" else apply_badnets_trigger(x[mask])
            pt = model(xt).argmax(dim=1)
            a_ok += int((pt == target_class).sum().item())
            a_tot += int(mask.sum().item())
    return 100.0 * c_ok / c_tot, 100.0 * a_ok / a_tot


def train_client_gpu(net, base_state, train_x, train_y, indices, device, lr,
                     steps=None, epochs=None, poison=False, trigger_mode="badnets",
                     dba_quadrant=0, use_aug=True, target_class=0, seed=0):
    """Train a single client on GPU for either a fixed number of SGD steps or local epochs."""
    set_seed(seed)
    net.load_state_dict(base_state)
    net.train()
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    idx_t = torch.tensor(indices, dtype=torch.long, device=device)
    cx = train_x.index_select(0, idx_t)
    cy = train_y.index_select(0, idx_t)
    n = cx.size(0)
    bs = 64

    def _run_batch(b_idx):
        x = cx.index_select(0, b_idx)
        if use_aug:
            x = augment_cifar_gpu(x)
        y = cy.index_select(0, b_idx)
        if poison:
            k = min(16, max(1, (x.size(0) + 3) // 4))
            x = x.clone()
            y = y.clone()
            if trigger_mode == "dba":
                x[:k] = apply_dba_trigger(x[:k], dba_quadrant)
            else:
                x[:k] = apply_badnets_trigger(x[:k])
            y[:k] = target_class
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(net(x), y).backward()
        opt.step()

    if epochs is not None:
        for _ in range(epochs):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, bs):
                _run_batch(perm[start:start + bs])
    else:
        done = 0
        while done < steps:
            perm = torch.randperm(n, device=device)
            for start in range(0, n, bs):
                if done >= steps:
                    break
                _run_batch(perm[start:start + bs])
                done += 1
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


# =====================================================================
# Clustering filters and aggregators (Paper Alg.1 / FLPoison / 3DFed / zhmzm / Smallest-k / Delta-Cos)
# =====================================================================

def compute_norms_and_vecs(base_state, uploads, param_keys):
    base_vec = torch.cat([base_state[k].double().reshape(-1) for k in param_keys]).numpy()
    abs_vecs = np.stack([torch.cat([u[k].double().reshape(-1) for k in param_keys]).numpy() for u in uploads], axis=0)
    delta_vecs = abs_vecs - base_vec[None, :]
    norms = np.linalg.norm(delta_vecs, axis=1).tolist()
    return norms, abs_vecs, delta_vecs, base_vec


def select_smallest_k(norms):
    k_keep = len(norms) // 2 + 1
    return sorted(int(i) for i in np.argsort(norms)[:k_keep])


def select_paper_alg1(abs_vecs, min_samples=1):
    n = len(abs_vecs)
    mcs = n // 2 + 1
    ms = mcs if min_samples == "default" else int(min_samples)
    cd = smp.cosine_distances(abs_vecs).astype(np.float64)
    cd = (cd + cd.T) / 2.0
    np.fill_diagonal(cd, 0.0)
    cl = hdbscan.HDBSCAN(
        min_cluster_size=mcs, min_samples=ms,
        allow_single_cluster=True, metric="precomputed",
    ).fit(cd)
    labels = cl.labels_
    if labels.max() < 0:
        return list(range(n))
    best_c = max(range(int(labels.max()) + 1), key=lambda c: int((labels == c).sum()))
    return [int(i) for i, lab in enumerate(labels) if lab == best_c]


def select_delta_cos(delta_vecs, min_samples=1):
    n = len(delta_vecs)
    mcs = n // 2 + 1
    ms = mcs if min_samples == "default" else int(min_samples)
    cd = smp.cosine_distances(delta_vecs).astype(np.float64)
    cd = (cd + cd.T) / 2.0
    np.fill_diagonal(cd, 0.0)
    cl = hdbscan.HDBSCAN(
        min_cluster_size=mcs, min_samples=ms,
        allow_single_cluster=True, metric="precomputed",
    ).fit(cd)
    labels = cl.labels_
    if labels.max() < 0:
        return list(range(n))
    best_c = max(range(int(labels.max()) + 1), key=lambda c: int((labels == c).sum()))
    return [int(i) for i, lab in enumerate(labels) if lab == best_c]


def select_flpoison(abs_vecs, min_samples=1):
    n = len(abs_vecs)
    mcs = n // 2 + 1
    ms = mcs if min_samples == "default" else int(min_samples)
    cl = hdbscan.HDBSCAN(
        metric="cosine", algorithm="generic",
        min_cluster_size=mcs, min_samples=ms, allow_single_cluster=True,
    ).fit(abs_vecs.astype(np.float64))
    sel = [int(i) for i, lab in enumerate(cl.labels_) if lab == 0]
    return sel if sel else list(range(n))


def select_3dfed_fc(uploads, param_keys):
    fc_keys = tuple(k for k in param_keys if "fc" in k)
    vecs = torch.stack([torch.cat([u[k].double().reshape(-1) for k in fc_keys]) for u in uploads]).numpy()
    cd = smp.cosine_distances(vecs).astype(np.float64)
    cd = (cd + cd.T) / 2.0
    np.fill_diagonal(cd, 0.0)
    cl = hdbscan.HDBSCAN(
        min_cluster_size=int(len(uploads) / 2 + 1), min_samples=1,
        allow_single_cluster=True, metric="precomputed",
    ).fit(cd)
    sel = [int(i) for i, lab in enumerate(cl.labels_) if lab != -1]
    return sel if sel else list(range(len(uploads)))


def select_zhmzm(uploads):
    flt_keys = tuple(k for k in uploads[0].keys() if k.split(".")[-1] != "num_batches_tracked")
    vecs = torch.stack([torch.cat([u[k].double().reshape(-1) for k in flt_keys]) for u in uploads])
    unit = F.normalize(vecs, dim=1)
    cos_list = (1.0 - unit @ unit.T).clamp(0.0, 2.0).numpy().astype(np.float64)
    cl = hdbscan.HDBSCAN(
        min_cluster_size=len(uploads) // 2 + 1, min_samples=1, allow_single_cluster=True,
    ).fit(cos_list)
    labels = cl.labels_
    if labels.max() < 0:
        return list(range(len(uploads)))
    best_c = max(range(int(labels.max()) + 1), key=lambda c: int((labels == c).sum()))
    return [int(i) for i, lab in enumerate(labels) if lab == best_c]


def rescale_uploads(base_state, uploads, mal_flags, gamma: float):
    """Direction-preserving rescaling of malicious updates for fixed-trajectory gamma=3 replay."""
    out = []
    for u, is_m in zip(uploads, mal_flags):
        if not is_m or abs(gamma - 1.0) < 1e-12:
            out.append(u)
            continue
        nu = {}
        for k, b in base_state.items():
            if torch.is_floating_point(b):
                nu[k] = (b.float() + gamma * (u[k].float() - b.float())).to(b.dtype)
            else:
                nu[k] = u[k].clone()
        out.append(nu)
    return out


def aggregate_fedavg(base_state, uploads):
    out = {}
    n = len(uploads)
    for k, b in base_state.items():
        if torch.is_floating_point(b):
            out[k] = (sum(u[k].float() for u in uploads) / n).to(b.dtype)
        else:
            out[k] = torch.stack([u[k] for u in uploads]).max(dim=0).values
    return out


def aggregate_clip_noise(base_state, uploads, sel, norms, param_keys, noise_mode="paper", seed=0):
    bound = float(np.median(norms))
    factors = [min(1.0, bound / max(nm, 1e-12)) for nm in norms]
    g = torch.Generator(device="cpu").manual_seed(seed)
    pset = set(param_keys)
    out = {}
    for k, b in base_state.items():
        if k in pset:
            val = b.float().clone()
            for idx in sel:
                val.add_(uploads[idx][k].float() - b.float(), alpha=factors[idx] / len(sel))
            if noise_mode == "flpoison":
                std = 1.2e-5 * bound * float(val.std().item()) if val.numel() > 1 else 0.0
            else:
                std = 0.001 * bound
            if std > 0:
                val += torch.randn(val.shape, generator=g, dtype=val.dtype) * std
            out[k] = val.to(b.dtype)
        elif torch.is_floating_point(b):
            out[k] = (sum(uploads[idx][k].float() for idx in sel) / len(sel)).to(b.dtype)
        else:
            out[k] = torch.stack([uploads[idx][k] for idx in sel]).max(dim=0).values
    return out, bound
