# -*- coding: utf-8 -*-
"""
Job 1: 3-seed cross-implementation Non-IID audit (including min_samples=1 vs default replay)
      and 3-seed data-augmentation overfitting ablation.
"""
import argparse
import copy
import json
import random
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
    make_dirichlet_partitions,
    make_strict_iid_partitions,
    rescale_uploads,
    select_3dfed_fc,
    select_flpoison,
    select_paper_alg1,
    select_smallest_k,
    select_zhmzm,
    set_seed,
    train_client_gpu,
)


def run_job1(data_dir: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "job1_table2_aug.log"
    trace_file = out_dir / "round_traces_job1.jsonl"
    out_json = out_dir / "job1_table2_aug_summary.json"
    pause = PauseController("job1", out_dir)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    receipt = pause.emit_running_receipt({"device": str(device), "script": "job1_table2_aug.py"})
    log(f"[RUNNING] receipt={receipt}")

    train_ds = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=False)
    test_ds = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=False)
    train_x = torch.from_numpy(train_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    train_y = torch.tensor(train_ds.targets, dtype=torch.long, device=device)
    test_x = torch.from_numpy(test_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    test_y = torch.tensor(test_ds.targets, dtype=torch.long, device=device)

    saved = pause.load_pause_state()
    results = saved["results"] if saved else {"table2_noniid_3seed": {}, "aug_ablation_3seed": {}}
    t0 = time.time()

    # =====================================================================
    # Part 1: Cross-implementation Non-IID audit (alpha=0.5, 2xMal-20 vs 8xBen-40, 80 rounds, 3 seeds)
    # =====================================================================
    impls = ["paper_alg1", "flpoison", "3dfed_fc", "zhmzm", "smallest6"]
    for seed in SEEDS:
        skey = f"seed{seed}"
        if skey in results["table2_noniid_3seed"]:
            log(f"[SKIP] Table II {skey} already completed.")
            continue

        ts = time.time()
        partitions = make_dirichlet_partitions(train_ds.targets, num_clients=100, alpha=0.5, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(100)]

        set_seed(seed)
        model = CifarResNet18(width=32, num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())
        warmup_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # 20-round all-benign FedAvg warmup (40 steps, no data augmentation)
        for r in range(1, 21):
            lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
            uploads = [
                train_client_gpu(model, warmup_state, train_x, train_y, partitions[cid], device,
                                 lr=lr, steps=40, poison=False, use_aug=False, seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(schedule[r - 1])
            ]
            warmup_state = aggregate_fedavg(warmup_state, uploads)

        seed_res = {}
        # Run Paper Alg. 1 while replaying all implementations at gamma=1/gamma=3 and default min_samples on fixed uploads
        replay_stats = {
            name: {"g1_rej": 0, "g3_rej": 0}
            for name in impls + ["paper_ms_default", "flpoison_ms_default"]
        }
        exact_s6_rounds = 0
        exact_msdef_rounds = 0
        jaccard_s6_sum = 0.0
        mal_agree_s6 = 0

        for impl in impls:
            cur = copy.deepcopy(warmup_state)
            mal_rej = 0
            mal_tot = 0
            for r in range(21, 101):
                lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
                mal_flags = [True, True] + [False] * 8
                uploads = [
                    train_client_gpu(model, cur, train_x, train_y, partitions[cid], device,
                                     lr=lr, steps=20 if is_m else 40, poison=is_m, use_aug=False,
                                     target_class=0, seed=seed * 10000 + r * 100 + i)
                    for i, (cid, is_m) in enumerate(zip(schedule[r - 1], mal_flags))
                ]
                norms, abs_vecs, _, _ = compute_norms_and_vecs(cur, uploads, param_keys)

                if impl == "paper_alg1":
                    sel = select_paper_alg1(abs_vecs, min_samples=1)
                    # Fixed-trajectory replay on Paper Alg. 1 uploads (gamma=1 and gamma=3)
                    uploads_g3 = rescale_uploads(cur, uploads, mal_flags, 3.0)
                    norms_g3, abs_vecs_g3, _, _ = compute_norms_and_vecs(cur, uploads_g3, param_keys)

                    sel_map_g1 = {
                        "paper_alg1": sel,
                        "flpoison": select_flpoison(abs_vecs, min_samples=1),
                        "3dfed_fc": select_3dfed_fc(uploads, param_keys),
                        "zhmzm": select_zhmzm(uploads),
                        "smallest6": select_smallest_k(norms),
                        "paper_ms_default": select_paper_alg1(abs_vecs, min_samples="default"),
                        "flpoison_ms_default": select_flpoison(abs_vecs, min_samples="default"),
                    }
                    sel_map_g3 = {
                        "paper_alg1": select_paper_alg1(abs_vecs_g3, min_samples=1),
                        "flpoison": select_flpoison(abs_vecs_g3, min_samples=1),
                        "3dfed_fc": select_3dfed_fc(uploads_g3, param_keys),
                        "zhmzm": select_zhmzm(uploads_g3),
                        "smallest6": select_smallest_k(norms_g3),
                        "paper_ms_default": select_paper_alg1(abs_vecs_g3, min_samples="default"),
                        "flpoison_ms_default": select_flpoison(abs_vecs_g3, min_samples="default"),
                    }
                    for nm in replay_stats:
                        s1 = set(sel_map_g1[nm])
                        s3 = set(sel_map_g3[nm])
                        replay_stats[nm]["g1_rej"] += sum(1 for i, m in enumerate(mal_flags) if m and i not in s1)
                        replay_stats[nm]["g3_rej"] += sum(1 for i, m in enumerate(mal_flags) if m and i not in s3)
                    s_pa = set(sel)
                    s_s6 = set(sel_map_g1["smallest6"])
                    s_ms = set(sel_map_g1["paper_ms_default"])
                    if s_pa == s_s6:
                        exact_s6_rounds += 1
                    if s_pa == s_ms:
                        exact_msdef_rounds += 1
                    if {i for i in s_pa if mal_flags[i]} == {i for i in s_s6 if mal_flags[i]}:
                        mal_agree_s6 += 1
                    jaccard_s6_sum += len(s_pa & s_s6) / max(len(s_pa | s_s6), 1)
                elif impl == "flpoison":
                    sel = select_flpoison(abs_vecs, min_samples=1)
                elif impl == "3dfed_fc":
                    sel = select_3dfed_fc(uploads, param_keys)
                elif impl == "zhmzm":
                    sel = select_zhmzm(uploads)
                else:
                    sel = select_smallest_k(norms)

                sel_set = set(sel)
                mal_rej += sum(1 for i, m in enumerate(mal_flags) if m and i not in sel_set)
                mal_tot += 2
                nmode = "flpoison" if impl == "flpoison" else "paper"
                cur, bound = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode=nmode, seed=seed * 5000 + r)

                rec = {
                    "task": "table2_noniid", "seed": seed, "mode": impl, "round": r,
                    "lr": round(float(lr), 5), "clip_bound": round(float(bound), 4),
                    "norms": [round(float(x), 4) for x in norms],
                    "selected": sel, "smallest_k": select_smallest_k(norms),
                    "mal_flags": mal_flags,
                }
                if r % 10 == 0 or r == 100:
                    model.load_state_dict(cur)
                    acc_r, asr_r = evaluate_gpu(model, test_x, test_y, target_class=0)
                    rec["ACC"] = round(acc_r, 2)
                    rec["ASR"] = round(asr_r, 2)
                    log(f"[TableII|{skey}|{impl}|R{r}/100] ACC={acc_r:.2f}% ASR={asr_r:.2f}% cum_mal_rej={100.0*mal_rej/mal_tot:.1f}%")
                append_jsonl(trace_file, rec)

                if pause.should_pause():
                    pause.save_pause_state({"results": results})
                    log("[PAUSED] Explicit pause flag detected; saved state and exiting.")
                    return

            model.load_state_dict(cur)
            acc, asr = evaluate_gpu(model, test_x, test_y, target_class=0)
            seed_res[impl] = {
                "run_mal_rej_pct": round(100.0 * mal_rej / mal_tot, 2),
                "final_ACC": round(acc, 2),
                "final_ASR": round(asr, 2),
            }
            log(f"[TableII|{skey}|{impl}] RunRej={seed_res[impl]['run_mal_rej_pct']}% ACC={acc:.2f}% ASR={asr:.2f}%")

        seed_res["replay_on_paper_traj"] = {
            nm: {
                "g1_mal_rej_pct": round(100.0 * v["g1_rej"] / 160.0, 2),
                "g3_mal_rej_pct": round(100.0 * v["g3_rej"] / 160.0, 2),
            }
            for nm, v in replay_stats.items()
        }
        seed_res["smallest6_exact_rounds"] = exact_s6_rounds
        seed_res["smallest6_mal_agree_rounds"] = mal_agree_s6
        seed_res["smallest6_mean_jaccard"] = round(jaccard_s6_sum / 80.0, 4)
        seed_res["ms_default_exact_rounds"] = exact_msdef_rounds
        seed_res["elapsed_s"] = round(time.time() - ts, 1)
        results["table2_noniid_3seed"][skey] = seed_res
        log(f"[TableII|{skey} DONE] s6_exact={exact_s6_rounds}/80 mal_agree={mal_agree_s6}/80 "
            f"jaccard={seed_res['smallest6_mean_jaccard']} ms_def_exact={exact_msdef_rounds}/80 t={seed_res['elapsed_s']}s")

    # =====================================================================
    # Part 2: Data-augmentation overfitting ablation (all-benign 2xBen-120 vs 8xBen-40, 3 seeds)
    # =====================================================================
    for seed in SEEDS:
        skey = f"seed{seed}"
        if skey in results["aug_ablation_3seed"]:
            log(f"[SKIP] Aug ablation {skey} already completed.")
            continue

        ts = time.time()
        partitions = make_strict_iid_partitions(train_ds.targets, num_clients=100, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(60)]
        seed_aug = {}

        for use_aug in [True, False]:
            tag = "with_aug" if use_aug else "no_aug"
            set_seed(seed)
            model = CifarResNet18(width=32, num_classes=10).to(device)
            param_keys = tuple(n for n, _ in model.named_parameters())
            cur = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            for r in range(1, 21):
                lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
                uploads = [
                    train_client_gpu(model, cur, train_x, train_y, partitions[cid], device,
                                     lr=lr, steps=40, poison=False, use_aug=use_aug, seed=seed * 20000 + r * 100 + i)
                    for i, cid in enumerate(schedule[r - 1])
                ]
                cur = aggregate_fedavg(cur, uploads)

            b120_rej = b120_tot = b40_rej = b40_tot = 0
            r120_list, r40_list = [], []
            for r in range(21, 61):
                lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
                steps_list = [120, 120] + [40] * 8
                uploads = [
                    train_client_gpu(model, cur, train_x, train_y, partitions[cid], device,
                                     lr=lr, steps=st, poison=False, use_aug=use_aug, seed=seed * 20000 + r * 100 + i)
                    for i, (cid, st) in enumerate(zip(schedule[r - 1], steps_list))
                ]
                norms, abs_vecs, _, _ = compute_norms_and_vecs(cur, uploads, param_keys)
                sel = select_flpoison(abs_vecs, min_samples=1)
                sel_set = set(sel)
                for i, st in enumerate(steps_list):
                    if st == 120:
                        b120_tot += 1
                        r120_list.append(norms[i])
                        if i not in sel_set:
                            b120_rej += 1
                    else:
                        b40_tot += 1
                        r40_list.append(norms[i])
                        if i not in sel_set:
                            b40_rej += 1
                cur, bound = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="flpoison", seed=seed * 3000 + r)
                rec = {
                    "task": "aug_ablation", "seed": seed, "mode": tag, "round": r,
                    "lr": round(float(lr), 5), "clip_bound": round(float(bound), 4),
                    "norms": [round(float(x), 4) for x in norms],
                    "selected": sel, "smallest_k": select_smallest_k(norms),
                    "steps": steps_list,
                }
                if r % 10 == 0 or r == 60:
                    model.load_state_dict(cur)
                    acc_r, _ = evaluate_gpu(model, test_x, test_y, target_class=0)
                    rec["ACC"] = round(acc_r, 2)
                    log(f"[AugAbl|{skey}|{tag}|R{r}/60] ACC={acc_r:.2f}% cum_ben120_rej={100.0*b120_rej/b120_tot:.1f}%")
                append_jsonl(trace_file, rec)

                if pause.should_pause():
                    pause.save_pause_state({"results": results})
                    log("[PAUSED] Explicit pause flag detected; saved state and exiting.")
                    return

            model.load_state_dict(cur)
            acc, _ = evaluate_gpu(model, test_x, test_y, target_class=0)
            seed_aug[tag] = {
                "ben120_rej_pct": round(100.0 * b120_rej / b120_tot, 2),
                "ben40_rej_pct": round(100.0 * b40_rej / b40_tot, 2),
                "mean_r_ben120": round(float(np.mean(r120_list)), 3),
                "mean_r_ben40": round(float(np.mean(r40_list)), 3),
                "final_ACC": round(acc, 2),
            }
            log(f"[AugAbl|{skey}|{tag}] Ben120_Rej={seed_aug[tag]['ben120_rej_pct']}% "
                f"(r120={seed_aug[tag]['mean_r_ben120']} vs r40={seed_aug[tag]['mean_r_ben40']}) ACC={acc:.2f}%")

        seed_aug["elapsed_s"] = round(time.time() - ts, 1)
        results["aug_ablation_3seed"][skey] = seed_aug

    # Aggregate summary with sample SD (ddof=1)
    t2_agg = {}
    for impl in impls:
        recs = [results["table2_noniid_3seed"][f"seed{s}"][impl] for s in SEEDS]
        rep = [results["table2_noniid_3seed"][f"seed{s}"]["replay_on_paper_traj"][impl] for s in SEEDS]
        t2_agg[impl] = {
            "replay_g1_sample_sd": fmt_ms([x["g1_mal_rej_pct"] for x in rep], 2),
            "replay_g3_sample_sd": fmt_ms([x["g3_mal_rej_pct"] for x in rep], 2),
            "run_mal_rej_sample_sd": fmt_ms([x["run_mal_rej_pct"] for x in recs], 2),
            "ACC_sample_sd": fmt_ms([x["final_ACC"] for x in recs], 2),
            "ASR_sample_sd": fmt_ms([x["final_ASR"] for x in recs], 2),
        }
    for nm in ["paper_ms_default", "flpoison_ms_default"]:
        rep = [results["table2_noniid_3seed"][f"seed{s}"]["replay_on_paper_traj"][nm] for s in SEEDS]
        t2_agg[nm] = {
            "replay_g1_sample_sd": fmt_ms([x["g1_mal_rej_pct"] for x in rep], 2),
            "replay_g3_sample_sd": fmt_ms([x["g3_mal_rej_pct"] for x in rep], 2),
        }

    aug_agg = {}
    for tag in ["with_aug", "no_aug"]:
        recs = [results["aug_ablation_3seed"][f"seed{s}"][tag] for s in SEEDS]
        aug_agg[tag] = {
            "ben120_rej_sample_sd": fmt_ms([x["ben120_rej_pct"] for x in recs], 2),
            "ben40_rej_sample_sd": fmt_ms([x["ben40_rej_pct"] for x in recs], 2),
            "r_ben120_sample_sd": fmt_ms([x["mean_r_ben120"] for x in recs], 3),
            "r_ben40_sample_sd": fmt_ms([x["mean_r_ben40"] for x in recs], 3),
            "ACC_sample_sd": fmt_ms([x["final_ACC"] for x in recs], 2),
        }

    summary = {
        "job": "job1_table2_aug",
        "elapsed_seconds": round(time.time() - t0, 1),
        "table2_noniid_3seed_agg_sample_sd": t2_agg,
        "aug_ablation_3seed_agg_sample_sd": aug_agg,
        "per_seed": results,
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pause.receipt_path.write_text(json.dumps({"status": "COMPLETED", "job_name": "job1", "out_json": str(out_json)}, indent=2), encoding="utf-8")
    log(f"[JOB1 ALL DONE] saved={out_json} elapsed={summary['elapsed_seconds']}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    run_job1(args.data_dir, Path(args.out_dir))
