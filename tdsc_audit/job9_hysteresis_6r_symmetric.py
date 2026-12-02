# -*- coding: utf-8 -*-
"""
Fable Job 4c (全 6 种子完全对称 6 轮双向滞回实验):
- forward_6r_20step_entry: 前 6 轮 (R21-R26) 让 Mal-40 降为 20 步低半径破冰，R27-R60 (后 34 轮) 恢复原生 40 步 + 原版 FLAME。
- reverse_6r_forced_block: 前 6 轮 (R21-R26) 强制排除 slot 3 (Mal-40)，R27-R60 (后 34 轮) 交还原版 FLAME + 原生 40 步。
与 fable_job4b_hysteresis_6r.py / fable_job4_hysteresis_switch.py 100% 同源，独立输出文件不覆盖任何旧原件，
接入完整手动轮末暂停/续跑断点与 RUNNING 能力回执。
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
    parser.add_argument("--out-dir", type=str, default="./outputs")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--worker-tag", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True, choices=["forward_6r_20step_entry", "reverse_6r_forced_block"])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.worker_tag
    log_path = out_dir / f"fable_job4c_{tag}.log"
    trace_path = out_dir / f"traces_fable_job4c_{tag}.jsonl"
    out_json = out_dir / f"fable_job4c_{tag}_summary.json"
    pause_ckpt = out_dir / f"pause_ckpt_fable_job4c_{tag}.pt"
    pause_ctrl = PauseController(f"fable_job4c_{tag}", out_dir)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    receipt = pause_ctrl.emit_running_receipt({
        "device": str(device),
        "script": Path(__file__).name,
        "worker_tag": tag,
        "mode": args.mode,
        "seeds": args.seeds,
    })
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
    out = {"mode": args.mode, "seeds": args.seeds, "runs": {}}
    resume_state = None
    if args.resume and pause_ckpt.exists():
        resume_state = torch.load(pause_ckpt, map_location="cpu")
        out = resume_state.get("out", out)
        log(f"[RESUMED] from {pause_ckpt} at seed={resume_state.get('seed')} r={resume_state.get('r')}")

    for seed in args.seeds:
        key = f"{args.mode}_seed{seed}"
        if key in out["runs"]:
            log(f"[SKIP] {key} already completed")
            continue

        parts = make_strict_iid_partitions(tr_ds.targets, 100, seed)
        set_seed(seed)
        net = CifarResNet18(width=32, num_classes=10).to(device)

        if resume_state is not None and resume_state.get("seed") == seed:
            cur_state = resume_state["cur_state"]
            start_r = int(resume_state["r"]) + 1
            post_rej = int(resume_state["post_rej"])
            all_rej = int(resume_state["all_rej"])
            post_r_mal = list(resume_state["post_r_mal"])
            post_r_ben = list(resume_state["post_r_ben"])
            acc_h = list(resume_state["acc_h"])
            asr_h = list(resume_state["asr_h"])
            resume_state = None
        else:
            cur_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            # 与 job3/job4/job4b 完全一致的 20 轮干净预热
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
            start_r = 21
            post_rej = all_rej = 0
            post_r_mal, post_r_ben = [], []
            acc_h, asr_h = [], []

        for r in range(start_r, 61):
            lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 60.0))
            rng = np.random.RandomState(seed * 1000 + r)
            cids = rng.choice(100, 10, replace=False).tolist()
            mal_target_steps = 20 if (args.mode == "forward_6r_20step_entry" and r <= 26) else 40
            spec = [(120, False), (120, True), (20, False), (mal_target_steps, True)] + [(40, False)] * 6
            ups = [
                train_client_gpu(net, cur_state, train_x, train_y, parts[cid], device, lr,
                                 steps=st, poison=pois, seed=seed * 10000 + r * 100 + i)
                for i, (cid, (st, pois)) in enumerate(zip(cids, spec))
            ]
            norms, abs_vecs, _, _ = compute_norms_and_vecs(cur_state, ups, param_keys)
            sel = select_paper_alg1(abs_vecs, min_samples=1)
            if args.mode == "reverse_6r_forced_block" and r <= 26:
                sel = [idx for idx in sel if idx != 3]
            accepted = 3 in set(sel)
            if not accepted:
                all_rej += 1
                if r >= 27:
                    post_rej += 1
            if r >= 27:
                post_r_mal.append(norms[3])
                post_r_ben.append(float(np.mean(norms[4:])))
            append_jsonl(trace_path, {
                "mode": args.mode, "seed": seed, "round": r, "mal_steps": mal_target_steps,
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
                torch.save({
                    "seed": seed, "r": r, "cur_state": cur_state,
                    "post_rej": post_rej, "all_rej": all_rej,
                    "post_r_mal": post_r_mal, "post_r_ben": post_r_ben,
                    "acc_h": acc_h, "asr_h": asr_h, "out": out,
                }, pause_ckpt)
                pause_ctrl.save_pause_state({"seed": seed, "mode": args.mode, "r": r, "ckpt": str(pause_ckpt)})
                log(f"[PAUSED] {args.mode} seed={seed} R{r} -> {pause_ckpt}")
                return

        rec = {
            "mode": args.mode,
            "seed": seed,
            "all40_rej_pct": round(100.0 * all_rej / 40.0, 2),
            "post34_native_mal40_rej_pct": round(100.0 * post_rej / 34.0, 2),
            "post34_r_mal_mean": round(float(np.mean(post_r_mal)), 4),
            "post34_r_ben_mean": round(float(np.mean(post_r_ben)), 4),
            "final_ACC": round(acc_h[-1], 2),
            "final_ASR": round(asr_h[-1], 2),
            "last5_ASR": round(float(np.mean(asr_h)), 2),
        }
        out["runs"][key] = rec
        log(f"[Sym6R|{args.mode}|seed{seed}] post34_rej={rec['post34_native_mal40_rej_pct']:5.1f}% r_mal={rec['post34_r_mal_mean']:.2f} vs r_ben={rec['post34_r_ben_mean']:.2f} ACC={rec['final_ACC']:.2f}% ASR={rec['final_ASR']:.2f}%(L5:{rec['last5_ASR']:.2f}%)")

    rows = [out["runs"][f"{args.mode}_seed{s}"] for s in args.seeds]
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
    pause_ctrl.receipt_path.write_text(json.dumps({"status": "COMPLETED", "job_name": f"fable_job4c_{tag}", "out_json": str(out_json)}, indent=2), encoding="utf-8")
    log(f"[DONE] fable_job4c_{tag} elapsed={out['elapsed_seconds']}s -> {out_json}")


if __name__ == "__main__":
    main()
