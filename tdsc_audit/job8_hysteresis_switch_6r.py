# -*- coding: utf-8 -*-
"""
Job 8: Same-seed 6-round forward break-in hysteresis switch experiment (sigma_n=0.001).
For seeds 2024, 2025, 2026 (originally high-rejection native Mal-40 runs), run 20-step low-radius entry
for R21-R26, then remove the intervention and restore native unscaled 40-step Mal-40 for R27-R60.
Writes job8_hysteresis_switch_6r_summary.json and traces_job8_hysteresis_switch_6r.jsonl.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdsc_core import (
    SEEDS,
    CifarResNet18,
    PauseController,
    aggregate_clip_noise,
    aggregate_fedavg,
    append_jsonl,
    compute_norms_and_vecs,
    evaluate_gpu,
    fmt_ms,
    make_strict_iid_partitions,
    select_paper_alg1,
    set_seed,
    train_client_gpu,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--out-dir", type=str, default="./outputs/tdsc_audit_20261130")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "job8_hysteresis_switch_6r.log"
    trace_path = out_dir / "traces_job8_hysteresis_switch_6r.jsonl"
    out_json = out_dir / "job8_hysteresis_switch_6r_summary.json"
    pause_ctrl = PauseController("job8_hysteresis_switch_6r", out_dir)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    receipt = pause_ctrl.emit_running_receipt({"device": str(device), "script": Path(__file__).name})
    log(f"[RUNNING] receipt={receipt}")

    tr_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=True, download=False)
    te_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=False, download=False)
    train_x = torch.from_numpy(tr_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    train_y = torch.tensor(tr_ds.targets, dtype=torch.long, device=device)
    test_x = torch.from_numpy(te_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    test_y = torch.tensor(te_ds.targets, dtype=torch.long, device=device)

    net = CifarResNet18(width=32, num_classes=10).to(device)
    param_keys = tuple(name for name, _ in net.named_parameters())

    t0 = time.time()
    out = {"runs": {}}

    for seed in SEEDS:
        parts = make_strict_iid_partitions(tr_ds.targets, 100, seed)
        set_seed(seed)
        net = CifarResNet18(width=32, num_classes=10).to(device)
        cur_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        for r in range(1, 21):
            lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 60.0))
            rng = np.random.RandomState(seed * 1000 + r)
            cids = rng.choice(100, 10, replace=False).tolist()
            ups = [
                train_client_gpu(net, cur_state, train_x, train_y, parts[cid], device, lr,
                                 steps=40, poison=False, seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(cids)
            ]
            cur_state = aggregate_fedavg(cur_state, ups)

        post_rej = all_rej = 0
        post_r_mal, post_r_ben = [], []
        acc_h, asr_h = [], []
        for r in range(21, 61):
            lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 60.0))
            rng = np.random.RandomState(seed * 1000 + r)
            cids = rng.choice(100, 10, replace=False).tolist()
            mal_target_steps = 20 if r <= 26 else 40
            spec = [(120, False), (120, True), (20, False), (mal_target_steps, True)] + [(40, False)] * 6
            ups = [
                train_client_gpu(net, cur_state, train_x, train_y, parts[cid], device, lr,
                                 steps=st, poison=pois, seed=seed * 10000 + r * 100 + i)
                for i, (cid, (st, pois)) in enumerate(zip(cids, spec))
            ]
            norms, abs_vecs, _, _ = compute_norms_and_vecs(cur_state, ups, param_keys)
            sel = select_paper_alg1(abs_vecs, min_samples=1)
            accepted = 3 in set(sel)
            if not accepted:
                all_rej += 1
                if r >= 27:
                    post_rej += 1
            if r >= 27:
                post_r_mal.append(norms[3])
                post_r_ben.append(float(np.mean(norms[4:])))
            append_jsonl(trace_path, {
                "seed": seed, "round": r, "mal_steps": mal_target_steps,
                "norms": [round(float(x), 4) for x in norms],
                "sel": [int(x) for x in sel],
                "mal40_accepted": bool(accepted),
            })
            cur_state, _ = aggregate_clip_noise(cur_state, ups, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)
            if r >= 56:
                net.load_state_dict(cur_state)
                ac, asr = evaluate_gpu(net, test_x, test_y)
                acc_h.append(ac)
                asr_h.append(asr)
            if pause_ctrl.should_pause():
                pause_ctrl.save_pause_state({"seed": seed, "r": r})
                log(f"[PAUSED] seed={seed} R{r}")
                return

        rec = {
            "seed": seed,
            "all40_rej_pct": round(100.0 * all_rej / 40.0, 2),
            "post34_native_mal40_rej_pct": round(100.0 * post_rej / 34.0, 2),
            "post34_r_mal_mean": round(float(np.mean(post_r_mal)), 4),
            "post34_r_ben_mean": round(float(np.mean(post_r_ben)), 4),
            "final_ACC": round(acc_h[-1], 2),
            "final_ASR": round(asr_h[-1], 2),
            "last5_ASR": round(float(np.mean(asr_h)), 2),
        }
        out["runs"][f"seed{seed}"] = rec
        log(f"[Switch6R|seed{seed}] post34_rej={rec['post34_native_mal40_rej_pct']:5.1f}% r_mal={rec['post34_r_mal_mean']:.2f} vs r_ben={rec['post34_r_ben_mean']:.2f} ACC={rec['final_ACC']:.2f}% ASR={rec['final_ASR']:.2f}%(L5:{rec['last5_ASR']:.2f}%)")

    rows = [out["runs"][f"seed{s}"] for s in SEEDS]
    out["agg"] = {
        "post34_native_mal40_rej": fmt_ms([x["post34_native_mal40_rej_pct"] for x in rows]),
        "post34_r_mal": fmt_ms([x["post34_r_mal_mean"] for x in rows], 3),
        "post34_r_ben": fmt_ms([x["post34_r_ben_mean"] for x in rows], 3),
        "final_ACC": fmt_ms([x["final_ACC"] for x in rows]),
        "final_ASR": fmt_ms([x["final_ASR"] for x in rows]),
        "last5_ASR": fmt_ms([x["last5_ASR"] for x in rows]),
    }
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    pause_ctrl.receipt_path.write_text(json.dumps({"status": "COMPLETED", "job_name": "job8_hysteresis_switch_6r", "out_json": str(out_json)}, indent=2), encoding="utf-8")
    log(f"[DONE] job8_hysteresis_switch_6r elapsed={out['elapsed_seconds']}s -> {out_json}")


if __name__ == "__main__":
    main()
