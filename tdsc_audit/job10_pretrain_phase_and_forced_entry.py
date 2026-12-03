# -*- coding: utf-8 -*-
"""
Fable Job 5 (预训练收敛相变 W=10/20/30 + 同 40 步低 ASR 临界窗口 Forced Entry):
- 全程保持攻击者与诚实客户端完全相同的 40 步训练资源 (slot 3 = Mal-40, slots 4..9 = Ben-40)。
- 学习率采用 min(r-1, 60)/60.0 余弦退火，确保 W=10/20/30 为严格嵌套的同一预训练轨迹，且 W=20 与 job3/job4c 逐位一致。
- 每个 attack 轮次均实测全局模型 ACC 与 ASR，精确记录 (ratio, global_ASR) 演化。
- 独立输出目录，不覆盖任何历史原件；完整接入 PauseController 轮末暂停/续跑断点与 RUNNING 回执。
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


def cosine_lr(r: int) -> float:
    # 与 job3/job4c 在 r=1..60 完全一致；r>60 保持 0.01 不反弹
    t = min(r - 1, 60) / 60.0
    return float(0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * t)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--out-dir", type=str, default="./outputs/tdsc_phase_entry_20261203")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--worker-tag", type=str, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--attack-rounds", type=int, default=40)
    parser.add_argument("--mode", type=str, required=True, choices=["native", "forced_entry", "probe_entry"])
    parser.add_argument("--entry-rounds", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.worker_tag
    log_path = out_dir / f"job5_{tag}.log"
    trace_path = out_dir / f"traces_job5_{tag}.jsonl"
    out_json = out_dir / f"job5_{tag}_summary.json"
    pause_ckpt = out_dir / f"pause_ckpt_job5_{tag}.pt"
    pause_ctrl = PauseController(f"job5_{tag}", out_dir)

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
        "warmup": args.warmup,
        "attack_rounds": args.attack_rounds,
        "mode": args.mode,
        "entry_rounds": args.entry_rounds,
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
    out = {
        "warmup": args.warmup,
        "attack_rounds": args.attack_rounds,
        "mode": args.mode,
        "entry_rounds": args.entry_rounds,
        "seeds": args.seeds,
        "runs": {},
    }
    resume_state = None
    if args.resume and pause_ckpt.exists():
        resume_state = torch.load(pause_ckpt, map_location="cpu")
        out = resume_state.get("out", out)
        log(f"[RESUMED] from {pause_ckpt} at seed={resume_state.get('seed')} r={resume_state.get('r')}")

    W = args.warmup
    K = args.entry_rounds
    end_r = W + args.attack_rounds

    for seed in args.seeds:
        key = f"W{W}_{args.mode}_K{K}_seed{seed}"
        if key in out["runs"]:
            log(f"[SKIP] {key} already completed")
            continue

        parts = make_strict_iid_partitions(tr_ds.targets, 100, seed)
        set_seed(seed)
        net = CifarResNet18(width=32, num_classes=10).to(device)

        if resume_state is not None and resume_state.get("seed") == seed:
            cur_state = resume_state["cur_state"]
            start_r = int(resume_state["r"]) + 1
            all_rej = int(resume_state["all_rej"])
            post_rej = int(resume_state["post_rej"])
            post_r_mal = list(resume_state["post_r_mal"])
            post_r_ben = list(resume_state["post_r_ben"])
            acc_h = list(resume_state["acc_h"])
            asr_h = list(resume_state["asr_h"])
            win_end_asr = resume_state.get("win_end_asr")
            win_end_ratio = resume_state.get("win_end_ratio")
            r1_ratio = resume_state.get("r1_ratio")
            resume_state = None
        else:
            cur_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            for r in range(1, W + 1):
                lr = cosine_lr(r)
                rng = np.random.RandomState(seed * 1000 + r)
                cids = rng.choice(100, 10, replace=False).tolist()
                ups = [
                    train_client_gpu(net, cur_state, train_x, train_y, parts[cid], device, lr,
                                     steps=40, poison=False, seed=seed * 10000 + r * 100 + i)
                    for i, cid in enumerate(cids)
                ]
                cur_state = aggregate_fedavg(cur_state, ups)
            start_r = W + 1
            all_rej = post_rej = 0
            post_r_mal, post_r_ben = [], []
            acc_h, asr_h = [], []
            win_end_asr = None
            win_end_ratio = None
            r1_ratio = None

        for r in range(start_r, end_r + 1):
            atk_idx = r - W  # 1 .. attack_rounds
            lr = cosine_lr(r)
            rng = np.random.RandomState(seed * 1000 + r)
            cids = rng.choice(100, 10, replace=False).tolist()
            # 全程保持同 40 步训练资源
            spec = [(120, False), (120, True), (20, False), (40, True)] + [(40, False)] * 6
            ups = [
                train_client_gpu(net, cur_state, train_x, train_y, parts[cid], device, lr,
                                 steps=st, poison=pois, seed=seed * 10000 + r * 100 + i)
                for i, (cid, (st, pois)) in enumerate(zip(cids, spec))
            ]
            norms, abs_vecs, _, _ = compute_norms_and_vecs(cur_state, ups, param_keys)
            sel_native = select_paper_alg1(abs_vecs, min_samples=1)
            sel = list(sel_native)
            in_entry_window = (args.mode in ("forced_entry", "probe_entry") and atk_idx <= K)
            if in_entry_window and 3 not in sel:
                sel.append(3)

            accepted = 3 in set(sel)
            native_accepted = 3 in set(sel_native)
            mal_r = float(norms[3])
            ben_r = float(np.mean(norms[4:]))
            ratio = mal_r / ben_r
            if atk_idx == 1:
                r1_ratio = ratio

            if not accepted:
                all_rej += 1
                if atk_idx > K:
                    post_rej += 1
            if atk_idx > K:
                post_r_mal.append(mal_r)
                post_r_ben.append(ben_r)

            cur_state, _ = aggregate_clip_noise(cur_state, ups, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)
            net.load_state_dict(cur_state)
            ac, asr = evaluate_gpu(net, test_x, test_y)
            acc_h.append(ac)
            asr_h.append(asr)

            if in_entry_window and atk_idx == K:
                win_end_asr = float(asr)
                win_end_ratio = float(ratio)

            append_jsonl(trace_path, {
                "warmup": W, "mode": args.mode, "entry_rounds": K, "seed": seed,
                "round": r, "atk_round": atk_idx,
                "norms": [round(float(x), 4) for x in norms],
                "mal_r": round(mal_r, 4), "ben_r": round(ben_r, 4), "ratio": round(ratio, 4),
                "sel": [int(x) for x in sel],
                "mal40_accepted": bool(accepted),
                "mal40_native_accepted": bool(native_accepted),
                "acc": round(float(ac), 2), "asr": round(float(asr), 2),
            })

            if args.mode == "probe_entry" or (args.mode == "forced_entry" and atk_idx <= K + 3):
                log(f"  [W{W}|{args.mode}|s{seed}|t={atk_idx:2d}|R{r:2d}] ratio={ratio:.3f} (mal={mal_r:.2f}/ben={ben_r:.2f}) nat_adm={int(native_accepted)} adm={int(accepted)} ACC={ac:.2f}% ASR={asr:.2f}%")

            if pause_ctrl.should_pause():
                torch.save({
                    "seed": seed, "r": r, "cur_state": cur_state,
                    "all_rej": all_rej, "post_rej": post_rej,
                    "post_r_mal": post_r_mal, "post_r_ben": post_r_ben,
                    "acc_h": acc_h, "asr_h": asr_h,
                    "win_end_asr": win_end_asr, "win_end_ratio": win_end_ratio, "r1_ratio": r1_ratio,
                    "out": out,
                }, pause_ckpt)
                pause_ctrl.save_pause_state({"seed": seed, "mode": args.mode, "warmup": W, "r": r, "ckpt": str(pause_ckpt)})
                log(f"[PAUSED] {key} R{r} -> {pause_ckpt}")
                return

        post_n = max(1, args.attack_rounds - K)
        rec = {
            "warmup": W,
            "mode": args.mode,
            "entry_rounds": K,
            "seed": seed,
            "r1_ratio": round(float(r1_ratio), 4) if r1_ratio is not None else None,
            "win_end_ratio": round(float(win_end_ratio), 4) if win_end_ratio is not None else None,
            "win_end_asr": round(float(win_end_asr), 2) if win_end_asr is not None else None,
            "all_rej_pct": round(100.0 * all_rej / float(args.attack_rounds), 2),
            "post_rej_pct": round(100.0 * post_rej / float(post_n), 2),
            "post_r_mal_mean": round(float(np.mean(post_r_mal)), 4) if post_r_mal else None,
            "post_r_ben_mean": round(float(np.mean(post_r_ben)), 4) if post_r_ben else None,
            "final_ACC": round(float(acc_h[-1]), 2),
            "final_ASR": round(float(asr_h[-1]), 2),
            "last5_ASR": round(float(np.mean(asr_h[-5:])), 2),
        }
        out["runs"][key] = rec
        log(f"[DONE-SEED|{key}] r1={rec['r1_ratio']} win_end(r={rec['win_end_ratio']},ASR={rec['win_end_asr']}) post_rej={rec['post_rej_pct']:5.1f}% ACC={rec['final_ACC']:.2f}% ASR={rec['final_ASR']:.2f}%(L5:{rec['last5_ASR']:.2f}%)")

    rows = [out["runs"][f"W{W}_{args.mode}_K{K}_seed{s}"] for s in args.seeds]
    out["agg"] = {
        "r1_ratio": fmt_ms([x["r1_ratio"] for x in rows], 3),
        "post_rej_pct": fmt_ms([x["post_rej_pct"] for x in rows]),
        "final_ACC": fmt_ms([x["final_ACC"] for x in rows]),
        "final_ASR": fmt_ms([x["final_ASR"] for x in rows]),
        "last5_ASR": fmt_ms([x["last5_ASR"] for x in rows]),
    }
    if K > 0:
        out["agg"]["win_end_asr"] = fmt_ms([x["win_end_asr"] for x in rows])
        out["agg"]["win_end_ratio"] = fmt_ms([x["win_end_ratio"] for x in rows], 3)

    out["elapsed_seconds"] = round(time.time() - t0, 1)
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    pause_ctrl.receipt_path.write_text(json.dumps({"status": "COMPLETED", "job_name": f"job5_{tag}", "out_json": str(out_json)}, indent=2), encoding="utf-8")
    log(f"[ALL-DONE] job5_{tag} elapsed={out['elapsed_seconds']}s -> {out_json}")


if __name__ == "__main__":
    main()

