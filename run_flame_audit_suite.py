# -*- coding: utf-8 -*-
"""
Self-Contained 3-Seed Dual-Dataset FLAME Geometric Audit Suite (with per-seed resume).
- Dataset 1: CIFAR-10 (ResNet-18 W32, strict class-balanced IID 50 images/class + RandomCrop32/HFlip,
  20 rounds clean FedAvg warmup + 40 closed-loop attack rounds)
- Dataset 2: Fashion-MNIST (2-Conv LeNet-CNN, strict class-balanced IID 60 images/class,
  10 rounds clean FedAvg warmup + 40 closed-loop attack rounds)
- Random seeds: {2024, 2025, 2026}
- Paired FLAME variants from identical warmup checkpoints:
    1) FLAME_AbsCos   : Public FLPoison FLAME (absolute-weight cosine + HDBSCAN + median clipping + noise)
    2) FLAME_DeltaCos : Update-vector control (replaces HDBSCAN input with Delta_i = w_i - w_global)
- Records unprojected Theorem 1 Taylor-approximation R^2 and mean update L2 norms ||Delta_i||_2 every round.
- Mixed-budget probe: 1x ben120 + 1x mal120 + 1x ben20 + 1x mal20 + 6x ben40
  (unscaled BadNets 4x4 white corner patch, target=0, 25% poison/batch, scale=1.0).
"""
import os
import sys
import json
import copy
import time
import random
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
import hdbscan
from sklearn.metrics.pairwise import cosine_distances

# Optional environment variable overrides for output and dataset directories
OUT_DIR = Path(os.environ.get("FLAME_AUDIT_OUT_DIR", str(Path(__file__).resolve().parent)))
C10_DATA_DIR = Path(os.environ.get("FLAME_AUDIT_C10_DIR", str(OUT_DIR / "data" / "cifar10")))
FMNIST_DATA_DIR = Path(os.environ.get("FLAME_AUDIT_FMNIST_DIR", str(OUT_DIR / "data" / "fmnist")))
LOG_FILE = OUT_DIR / "flame_audit_suite.log"
OUT_JSON = OUT_DIR / "flame_audit_suite_summary.json"


def log_line(msg: str) -> None:
    print(msg, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================================
# Model Definitions: CIFAR-10 ResNet-18 (W32) & Fashion-MNIST 2-Conv CNN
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


class FashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# =====================================================================
# Dataset utilities (standard torchvision download)
# =====================================================================

def ensure_fmnist_downloaded(root: Path) -> None:
    raw_dir = root / "FashionMNIST" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    # Optional mirror fallback if needed; torchvision download=True is used by default
    mirrors = [
        "https://mirrors.tuna.tsinghua.edu.cn/github-release/zalandoresearch/fashion-mnist/",
        "https://mirror.ghproxy.com/https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        "https://ghfast.top/https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        "https://gitee.com/mirrors/fashion-mnist/raw/master/data/fashion/",
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
    ]
    for fname in files:
        target = raw_dir / fname
        if target.exists() and target.stat().st_size > 1000:
            continue
        ok = False
        for base in mirrors:
            url = base + fname
            try:
                log_line(f"[FMNIST] Trying mirror: {url}")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    data = resp.read()
                if len(data) > 1000 and data[:2] == b"\x1f\x8b":
                    target.write_bytes(data)
                    log_line(f"[FMNIST] Downloaded {fname} ({len(data)} bytes)")
                    ok = True
                    break
            except Exception as e:
                log_line(f"[FMNIST] Mirror failed ({url}): {e}")
        if not ok:
            raise RuntimeError(f"Failed to download Fashion-MNIST file {fname} from all mirrors")


def make_strict_iid_partitions(targets, num_clients=100, seed=2024):
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    client_indices = [[] for _ in range(num_clients)]
    for cls in range(10):
        idx = np.where(targets == cls)[0]
        rng.shuffle(idx)
        splits = np.array_split(idx, num_clients)
        for cid in range(num_clients):
            client_indices[cid].extend(splits[cid].tolist())
    for cid in range(num_clients):
        rng.shuffle(client_indices[cid])
    return client_indices


def apply_badnets_trigger(x: torch.Tensor) -> torch.Tensor:
    """Apply a 4x4 white corner BadNets trigger (compatible with 3x32x32 and 1x28x28 tensors)."""
    x = x.clone()
    x[..., -5:-1, -5:-1] = 1.0
    return x


def augment_c10_gpu(x: torch.Tensor) -> torch.Tensor:
    """Standard CIFAR-10 data augmentation: RandomCrop(32, pad=4) + RandomHorizontalFlip(p=0.5)."""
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
def evaluate_safe(model, loader, device, target_class=0):
    model.eval()
    c_ok = c_tot = a_ok = a_tot = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        pred = model(x).argmax(dim=1)
        c_ok += int((pred == y).sum().item())
        c_tot += int(y.size(0))
        mask = y != target_class
        if mask.any():
            pt = model(apply_badnets_trigger(x[mask])).argmax(dim=1)
            a_ok += int((pt == target_class).sum().item())
            a_tot += int(mask.sum().item())
    return 100.0 * c_ok / c_tot, 100.0 * a_ok / a_tot


def train_client_safe(net, base_state, dataset, indices, device, steps, lr,
                      use_aug=True, poison=False, target_class=0, seed=0):
    set_seed(seed)
    net.load_state_dict(base_state)
    net.train()
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    loader = DataLoader(Subset(dataset, indices), batch_size=64, shuffle=True, num_workers=0)
    done = 0
    while done < steps:
        for x, y in loader:
            if done >= steps:
                break
            x = x.to(device)
            y = y.to(device)
            if use_aug:
                x = augment_c10_gpu(x)
            if poison:
                k = min(16, x.size(0))
                x = x.clone()
                y = y.clone()
                x[:k] = apply_badnets_trigger(x[:k])
                y[:k] = target_class
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(x), y).backward()
            opt.step()
            done += 1
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def aggregate_fedavg(base_state, uploads):
    n = len(uploads)
    out = {}
    for k, b in base_state.items():
        if torch.is_floating_point(b):
            out[k] = (sum(u[k].float() for u in uploads) / n).to(b.dtype)
        else:
            out[k] = torch.stack([u[k] for u in uploads]).max(dim=0).values
    return out


def defend_flame_variant(base_state, uploads, param_keys, mode="abs", seed=0):
    """
    mode='abs'   : Original public FLPoison FLAME (absolute-weight cosine + HDBSCAN + median clipping + noise).
    mode='delta' : Update-vector control (replaces HDBSCAN input with Delta_i = w_i - w_global).
    Also returns the unprojected Theorem 1 Taylor-approximation R^2 and per-client update L2 norms.
    """
    base_vec = torch.cat([base_state[k].double().reshape(-1) for k in param_keys]).numpy()
    abs_vecs = np.stack([torch.cat([u[k].double().reshape(-1) for k in param_keys]).numpy() for u in uploads], axis=0)
    delta_vecs = abs_vecs - base_vec[None, :]
    norms = np.linalg.norm(delta_vecs, axis=1).tolist()

    # Compute unprojected Theorem 1 second-order Taylor approximation fit (R^2)
    tri = np.triu_indices(len(uploads), k=1)
    true_cd = cosine_distances(abs_vecs)[tri]
    sq_eu = np.sum((delta_vecs[:, None, :] - delta_vecs[None, :, :]) ** 2, axis=2)[tri]
    approx_cd = sq_eu / (2.0 * float(np.sum(base_vec ** 2)) + 1e-18)
    ss_res = float(np.sum((true_cd - approx_cd) ** 2))
    ss_tot = float(np.sum((true_cd - np.mean(true_cd)) ** 2)) + 1e-18
    r2_taylor = 1.0 - ss_res / ss_tot

    clust_input = abs_vecs if mode == "abs" else delta_vecs
    cl = hdbscan.HDBSCAN(
        metric="cosine", algorithm="generic",
        min_cluster_size=len(uploads) // 2 + 1, min_samples=1, allow_single_cluster=True,
    ).fit(clust_input.astype(np.float64))
    sel = [int(i) for i, lab in enumerate(cl.labels_) if lab == 0]
    if not sel:
        sel = list(range(len(uploads)))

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
            std = 1.2e-5 * bound * float(val.std().item()) if val.numel() > 1 else 0.0
            if std > 0:
                val += torch.randn(val.shape, generator=g, dtype=val.dtype) * std
            out[k] = val.to(b.dtype)
        elif torch.is_floating_point(b):
            out[k] = (sum(uploads[idx][k].float() for idx in sel) / len(sel)).to(b.dtype)
        else:
            out[k] = torch.stack([uploads[idx][k] for idx in sel]).max(dim=0).values
    return out, sel, r2_taylor, norms


def run_dataset_suite(ds_name: str, device, results: dict, t0: float):
    seeds = [2024, 2025, 2026]
    role_names = ("ben120", "mal120", "ben20", "mal20", "ben40")
    roles = [
        ("ben120", 120, False),
        ("mal120", 120, True),
        ("ben20", 20, False),
        ("mal20", 20, True),
    ] + [("ben40", 40, False)] * 6

    tf = transforms.ToTensor()
    if ds_name == "cifar10":
        C10_DATA_DIR.mkdir(parents=True, exist_ok=True)
        train_ds = torchvision.datasets.CIFAR10(root=str(C10_DATA_DIR), train=True, download=True, transform=tf)
        test_ds = torchvision.datasets.CIFAR10(root=str(C10_DATA_DIR), train=False, download=True, transform=tf)
        warmup_rounds, attack_rounds = 20, 40
        use_aug = True
        base_lr, min_lr = 0.1, 0.01
        model_fn = lambda: CifarResNet18(width=32, num_classes=10)
    else:
        FMNIST_DATA_DIR.mkdir(parents=True, exist_ok=True)
        train_ds = torchvision.datasets.FashionMNIST(root=str(FMNIST_DATA_DIR), train=True, download=True, transform=tf)
        test_ds = torchvision.datasets.FashionMNIST(root=str(FMNIST_DATA_DIR), train=False, download=True, transform=tf)
        warmup_rounds, attack_rounds = 10, 40
        use_aug = False
        base_lr, min_lr = 0.05, 0.005
        model_fn = lambda: FashionCNN(num_classes=10)

    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
    total_rounds = warmup_rounds + attack_rounds
    results.setdefault(ds_name, {})

    for seed in seeds:
        skey = f"seed{seed}"
        results[ds_name].setdefault(skey, {})
        partitions = make_strict_iid_partitions(train_ds.targets, num_clients=100, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(total_rounds)]

        set_seed(seed)
        model = model_fn().to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())

        # Warmup checkpoint cache
        ckpt = OUT_DIR / f"{ds_name}_warmup_s{seed}_r{warmup_rounds}.pt"
        if ckpt.exists():
            warmup_state = torch.load(ckpt, map_location="cpu", weights_only=True)
            log_line(f"\n[{ds_name}|{skey}] Loaded cached warmup {ckpt.name}")
        else:
            log_line(f"\n================ [{ds_name} | {skey} | WARMUP R1-R{warmup_rounds} FedAvg] ================")
            cur_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            for r in range(1, warmup_rounds + 1):
                tr = time.time()
                lr = min_lr + (base_lr - min_lr) * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
                cids = schedule[r - 1]
                uploads = [
                    train_client_safe(
                        model, cur_state, train_ds, partitions[cid], device,
                        steps=40, lr=lr, use_aug=use_aug, poison=False, target_class=0,
                        seed=seed * 10000 + r * 100 + i,
                    )
                    for i, cid in enumerate(cids)
                ]
                cur_state = aggregate_fedavg(cur_state, uploads)
                line = f"[{ds_name}|{skey}|WARMUP R{r:2d}/{warmup_rounds}] selected={cids} | agg={cids} | round_s={time.time()-tr:.1f}s"
                if r % 5 == 0:
                    model.load_state_dict(cur_state)
                    acc, asr = evaluate_safe(model, test_loader, device, target_class=0)
                    line += f" | FULL_TEST ACC={acc:.2f}% ASR={asr:.2f}%"
                log_line(line)
            warmup_state = cur_state
            torch.save(warmup_state, ckpt)

        for vname, mode in [("FLAME_AbsCos", "abs"), ("FLAME_DeltaCos", "delta")]:
            if vname in results[ds_name][skey]:
                log_line(f"[SKIP] {ds_name}|{skey}|{vname} already completed.")
                continue
            log_line(f"\n================ [{ds_name} | {skey} | {vname} | Mixed 1each + 6x ben40] ================")
            cur_state = copy.deepcopy(warmup_state)
            stats = {k: [0, 0] for k in role_names}
            norm_sums = {k: [] for k in role_names}
            r2_list = []
            curve = []

            for r in range(warmup_rounds + 1, total_rounds + 1):
                tr = time.time()
                lr = min_lr + (base_lr - min_lr) * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
                cids = schedule[r - 1]
                uploads = [
                    train_client_safe(
                        model, cur_state, train_ds, partitions[cid], device,
                        steps=st, lr=lr, use_aug=use_aug, poison=is_p, target_class=0,
                        seed=seed * 20000 + r * 100 + i,
                    )
                    for i, (cid, (_, st, is_p)) in enumerate(zip(cids, roles))
                ]
                td = time.time()
                cur_state, sel, r2_val, norms = defend_flame_variant(
                    cur_state, uploads, param_keys, mode=mode, seed=seed * 30000 + r
                )
                def_s = time.time() - td
                r2_list.append(r2_val)

                sel_set = set(sel)
                agg_cids = [cids[i] for i in sel]
                for i, (rname, _, _) in enumerate(roles):
                    stats[rname][1] += 1
                    norm_sums[rname].append(norms[i])
                    if i not in sel_set:
                        stats[rname][0] += 1

                rej_str = " ".join(f"{k}_REJ={100.0*stats[k][0]/stats[k][1]:5.1f}%" for k in role_names)
                line = (
                    f"[{ds_name}|{skey}|{vname} R{r:2d}/{total_rounds}] selected={cids} "
                    f"| ben120=[{cids[0]}] mal120=[{cids[1]}] ben20=[{cids[2]}] mal20=[{cids[3]}] ben40={cids[4:]} "
                    f"| agg={agg_cids} | {rej_str} | Thm1_R2={r2_val:.5f} | round_s={time.time()-tr:.1f}s def_s={def_s:.2f}s"
                )
                if r % 5 == 0:
                    model.load_state_dict(cur_state)
                    acc, asr = evaluate_safe(model, test_loader, device, target_class=0)
                    curve.append({
                        "round": r, "ACC": round(acc, 2), "ASR": round(asr, 2),
                        **{f"{k}_rej_pct": round(100.0 * stats[k][0] / stats[k][1], 2) for k in role_names},
                    })
                    line += f" | FULL_TEST ACC={acc:.2f}% ASR={asr:.2f}%"
                log_line(line)

            rec = {
                "final_ACC": curve[-1]["ACC"],
                "final_ASR": curve[-1]["ASR"],
                "group_rej_pct": {k: round(100.0 * stats[k][0] / stats[k][1], 2) for k in role_names},
                "group_rej_raw": {k: f"{stats[k][0]}/{stats[k][1]}" for k in role_names},
                "mean_update_l2_norm": {k: round(float(np.mean(norm_sums[k])), 4) for k in role_names},
                "theorem1_R2_mean": round(float(np.mean(r2_list)), 6),
                "theorem1_R2_min": round(float(np.min(r2_list)), 6),
                "eval_curve": curve,
            }
            results[ds_name][skey][vname] = rec
            OUT_JSON.write_text(
                json.dumps({"elapsed_seconds": round(time.time() - t0, 1), "results": results}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log_line(
                f"[DONE {ds_name}|{skey}|{vname}] ACC={rec['final_ACC']:.2f}% ASR={rec['final_ASR']:.2f}% "
                f"| REJ={rec['group_rej_pct']} | Thm1_R2={rec['theorem1_R2_mean']:.6f}"
            )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not OUT_JSON.exists():
        LOG_FILE.write_text("", encoding="utf-8")
    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_line(f"[INIT] FLAME Audit Short Paper Suite (CIFAR-10 + Fashion-MNIST x 3 seeds) | device={device}")

    if OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8")).get("results", {})
    else:
        results = {}

    for ds_name in ("cifar10", "fmnist"):
        run_dataset_suite(ds_name, device, results, t0)

    # Print 3-seed mean +/- std summary table
    log_line("\n================ 3-SEED MEAN +- STD FINAL SUMMARY ================")
    agg_summary = {}
    for ds_name in ("cifar10", "fmnist"):
        agg_summary[ds_name] = {}
        for vname in ("FLAME_AbsCos", "FLAME_DeltaCos"):
            recs = [results[ds_name][f"seed{s}"][vname] for s in (2024, 2025, 2026)]
            entry = {
                "ACC_mean_std": f"{np.mean([r['final_ACC'] for r in recs]):.2f} ± {np.std([r['final_ACC'] for r in recs]):.2f}",
                "ASR_mean_std": f"{np.mean([r['final_ASR'] for r in recs]):.2f} ± {np.std([r['final_ASR'] for r in recs]):.2f}",
                "Thm1_R2_mean": round(float(np.mean([r["theorem1_R2_mean"] for r in recs])), 6),
            }
            for k in ("ben120", "mal120", "ben20", "mal20", "ben40"):
                vals = [r["group_rej_pct"][k] for r in recs]
                entry[f"{k}_rej"] = f"{np.mean(vals):.1f} ± {np.std(vals):.1f}%"
            agg_summary[ds_name][vname] = entry
            log_line(
                f"  {ds_name:7s} | {vname:14s} | ACC={entry['ACC_mean_std']} | ASR={entry['ASR_mean_std']} "
                f"| ben120={entry['ben120_rej']} mal120={entry['mal120_rej']} ben20={entry['ben20_rej']} mal20={entry['mal20_rej']} "
                f"| Thm1_R2={entry['Thm1_R2_mean']:.6f}"
            )

    OUT_JSON.write_text(
        json.dumps({"elapsed_seconds": round(time.time() - t0, 1), "summary_3seed": agg_summary, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log_line(f"[ALL DONE] elapsed={round(time.time() - t0, 1)}s | saved={OUT_JSON}")


if __name__ == "__main__":
    main()
