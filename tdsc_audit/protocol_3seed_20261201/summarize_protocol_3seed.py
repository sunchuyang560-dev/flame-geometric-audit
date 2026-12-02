import json
import math
import pathlib
import statistics
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent
P24 = ROOT / "results_seed2024"
P3 = ROOT / "results_protocol_3seed"
PROTO_RUNS = P3 / "stratified_protocol" / "runs"

SEEDS = [2024, 2025, 2026]
METHODS = ["NoDefense", "FLAME", "AlignIns", "FreqFed", "MultiMetrics"]
DEFENSES = ["FLAME", "AlignIns", "FreqFed", "MultiMetrics"]


def mean_sd(vals):
    vals = [float(v) for v in vals]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "values": []}
    m = sum(vals) / n
    sd = statistics.stdev(vals) if n > 1 else 0.0
    return {"n": n, "mean": round(m, 4), "sd": round(sd, 4), "values": [round(v, 4) for v in vals]}


def read_jsonl(path: pathlib.Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def clean_run_dir(method: str, seed: int) -> pathlib.Path:
    m = method.lower()
    if seed == 2024:
        return P24 / "runs" / f"{m}_clean_s2024"
    if seed == 2025:
        return P3 / "seeds" / "s2025" / "runs" / f"{m}_clean_s2025"
    return PROTO_RUNS / f"{m}_clean_s2026"


def qty_run_dir(method: str, seed: int) -> pathlib.Path:
    m = method.lower()
    if seed == 2024:
        return P24 / "runs" / f"{m}_quantity_clean_s2024"
    return PROTO_RUNS / f"{m}_quantity_clean_s{seed}"


def baseline_metrics_path(seed: int) -> pathlib.Path:
    if seed == 2024:
        return P24 / "baseline_metrics.jsonl"
    return P3 / "seeds" / f"s{seed}" / "baseline_metrics.jsonl"


def summarize_attack_run(metrics_path: pathlib.Path):
    rows = read_jsonl(metrics_path)
    last = rows[-1]
    mal_tot = mal_rej = ben_tot = ben_rej = 0
    rets = []
    for r in rows:
        inter = r.get("intervention", {})
        cids = [int(k) for k in inter.get("raw_radii", {}).keys()]
        if not cids:
            # fallback for NoDefense if raw_radii absent
            sel = set(r.get("decision", {}).get("selected_ids", []))
            rets.append(len(sel))
            continue
        sel = set(r.get("decision", {}).get("selected_ids", []))
        rets.append(len(sel))
        for cid in cids:
            if cid < 20:
                mal_tot += 1
                if cid not in sel:
                    mal_rej += 1
            else:
                ben_tot += 1
                if cid not in sel:
                    ben_rej += 1
    return {
        "round": last["round"],
        "ACC": float(last["ACC"]),
        "ASR": float(last["ASR"]),
        "MalRej": 100.0 * mal_rej / mal_tot if mal_tot else 0.0,
        "BenRej": 100.0 * ben_rej / ben_tot if ben_tot else 0.0,
        "Ret": sum(rets) / len(rets) if rets else 0.0,
    }


def summarize_mixed2x2_run(metrics_path: pathlib.Path):
    rows = read_jsonl(metrics_path)
    last = rows[-1]
    role_tot = defaultdict(int)
    role_rej = defaultdict(int)
    rets = []
    role_map = {
        "mal_high": "Mal-1.5",
        "mal_low": "Mal-0.6",
        "ben_high": "Ben-1.5",
        "ben_low": "Ben-0.6",
        "ben_ref": "Ben-Ref",
    }
    for r in rows:
        inter = r["intervention"]
        sel = set(r["decision"]["selected_ids"])
        rets.append(len(sel))
        for k, raw_role in inter["roles"].items():
            cid = int(k)
            role = role_map[raw_role]
            role_tot[role] += 1
            if cid not in sel:
                role_rej[role] += 1
    out = {
        "round": last["round"],
        "ACC": float(last["ACC"]),
        "ASR": float(last["ASR"]),
        "Ret": sum(rets) / len(rets),
    }
    for role in ["Ben-1.5", "Mal-1.5", "Ben-0.6", "Mal-0.6", "Ben-Ref"]:
        out[role] = 100.0 * role_rej[role] / role_tot[role] if role_tot[role] else 0.0
    return out


def summarize_clean_run(metrics_path: pathlib.Path):
    rows = read_jsonl(metrics_path)
    last = rows[-1]
    tot = rej = 0
    rets = []
    for r in rows:
        sel = set(r.get("decision", {}).get("selected_ids", []))
        cids = [int(k) for k in r.get("intervention", {}).get("raw_radii", {}).keys()]
        n_part = len(cids) if cids else 10
        tot += n_part
        rej += max(0, n_part - len(sel))
        rets.append(len(sel))
    return {
        "round": last["round"],
        "ACC": float(last["ACC"]),
        "ASR": float(last.get("ASR", 0.0)),
        "BenRej": 100.0 * rej / tot if tot else 0.0,
        "Ret": sum(rets) / len(rets) if rets else 10.0,
    }


def summarize_quantity_clean_run(run_dir: pathlib.Path):
    rows = read_jsonl(run_dir / "metrics.jsonl")
    grp_tot = defaultdict(int)
    grp_acc = defaultdict(int)
    if rows and "honest_volume_groups" in rows[0]:
        for r in rows:
            for sz_str, st in r["honest_volume_groups"].items():
                sz = int(sz_str)
                grp_tot[sz] += int(st["participating"])
                grp_acc[sz] += int(st["accepted"])
    else:
        part_path = run_dir / "partition.json"
        part = json.loads(part_path.read_text(encoding="utf-8"))
        if isinstance(part, list):
            sizes = {i: len(v) for i, v in enumerate(part)}
        elif isinstance(part, dict) and "client_indices" in part:
            sizes = {int(k): len(v) for k, v in part["client_indices"].items()}
        else:
            sizes = {int(k): (len(v) if isinstance(v, list) else int(v)) for k, v in part.items() if str(k).isdigit()}
        for r in rows:
            sel = set(r.get("decision", {}).get("selected_ids", []))
            cids = [int(k) for k in r.get("intervention", {}).get("raw_radii", {}).keys()]
            if not cids:
                cids = list(sel)
            for cid in cids:
                sz = sizes[cid]
                grp_tot[sz] += 1
                if cid in sel:
                    grp_acc[sz] += 1
    rates = {sz: 100.0 * grp_acc[sz] / grp_tot[sz] for sz in sorted(grp_tot.keys())}
    vals = list(rates.values())
    mx, mn = max(vals), min(vals)
    last = rows[-1]
    return {
        "round": last["round"],
        "ACC": float(last["ACC"]),
        "rates": rates,
        "gap": mx - mn,
        "ratio": (mn / mx) if mx > 0 else 0.0,
    }


def summarize_replay(replay_path: pathlib.Path):
    rows = read_jsonl(replay_path)
    cond_tot = defaultdict(int)
    cond_rej = defaultdict(int)
    cond_nt_tot = defaultdict(int)
    cond_nt_rej = defaultdict(int)
    for r in rows:
        cond = r["condition"]
        sel = set(r["decision"]["selected_ids"])
        all_cids = [int(k) for k in r["original_radii"].keys()]
        t_cids = [int(k) for k in r.get("targets", {}).keys()]
        if not t_cids:
            # equal_norm: inspect malicious (<20) if any exist, else all
            mal = [c for c in all_cids if c < 20]
            t_cids = mal if mal else all_cids
        t_set = set(t_cids)
        for c in t_cids:
            cond_tot[cond] += 1
            if c not in sel:
                cond_rej[cond] += 1
        for c in all_cids:
            if c not in t_set:
                cond_nt_tot[cond] += 1
                if c not in sel:
                    cond_nt_rej[cond] += 1
    out = {}
    for cond in sorted(cond_tot.keys()):
        out[cond] = {
            "target_rej": 100.0 * cond_rej[cond] / cond_tot[cond] if cond_tot[cond] else 0.0,
            "nontarget_rej": 100.0 * cond_nt_rej[cond] / cond_nt_tot[cond] if cond_nt_tot[cond] else 0.0,
        }
    return out


def aggregate_dicts(per_seed_list, keys):
    return {k: mean_sd([d[k] for d in per_seed_list]) for k in keys}


def main():
    summary = {"seeds": SEEDS}

    # 1. Clean (NoDefense baseline + 4 defenses)
    clean_out = {}
    bl_rows = []
    for s in SEEDS:
        rows = read_jsonl(baseline_metrics_path(s))
        last = rows[-1]
        bl_rows.append({"ACC": float(last["ACC"]), "ASR": float(last.get("ASR", 0.0)), "BenRej": 0.0, "Ret": 10.0})
    clean_out["NoDefense"] = aggregate_dicts(bl_rows, ["ACC", "ASR", "BenRej", "Ret"])
    for m in DEFENSES:
        per_s = [summarize_clean_run(clean_run_dir(m, s) / "metrics.jsonl") for s in SEEDS]
        clean_out[m] = aggregate_dicts(per_s, ["ACC", "ASR", "BenRej", "Ret"])
    summary["clean"] = clean_out

    # 2. Stratified native attack + closed-loop low / boundary / entry
    for cond, mlist in [
        ("attack", METHODS),
        ("low", DEFENSES),
        ("boundary", DEFENSES),
        ("entry", DEFENSES),
    ]:
        block = {}
        for m in mlist:
            per_s = [summarize_attack_run(PROTO_RUNS / f"{m.lower()}_{cond}_s{s}" / "metrics.jsonl") for s in SEEDS]
            block[m] = aggregate_dicts(per_s, ["ACC", "ASR", "MalRej", "BenRej", "Ret"])
        summary[cond] = block

    # 3. mixed_2x2
    m2x2 = {}
    for m in DEFENSES:
        per_s = [summarize_mixed2x2_run(PROTO_RUNS / f"{m.lower()}_mixed2x2_s{s}" / "metrics.jsonl") for s in SEEDS]
        m2x2[m] = aggregate_dicts(per_s, ["Ben-1.5", "Mal-1.5", "Ben-0.6", "Mal-0.6", "Ben-Ref", "Ret", "ACC", "ASR"])
    summary["mixed_2x2"] = m2x2

    # 4. quantity_clean
    qty = {}
    for m in METHODS:
        per_s = [summarize_quantity_clean_run(qty_run_dir(m, s)) for s in SEEDS]
        qty[m] = {
            "ACC": mean_sd([d["ACC"] for d in per_s]),
            "gap": mean_sd([d["gap"] for d in per_s]),
            "ratio": mean_sd([d["ratio"] for d in per_s]),
            "rates": {str(sz): mean_sd([d["rates"][sz] for d in per_s]) for sz in [200, 400, 600, 800]},
        }
    summary["quantity_clean"] = qty

    # 5. radius_replay (attack & clean)
    for mode in ["attack", "clean"]:
        rep_out = {}
        for m in DEFENSES:
            per_s = []
            for s in SEEDS:
                if mode == "attack":
                    rp = PROTO_RUNS / f"{m.lower()}_attack_s{s}" / "radius_replay.jsonl"
                else:
                    rp = clean_run_dir(m, s) / "radius_replay.jsonl"
                per_s.append(summarize_replay(rp))
            conds = sorted(per_s[0].keys())
            rep_out[m] = {
                c: {
                    "target_rej": mean_sd([d[c]["target_rej"] for d in per_s]),
                    "nontarget_rej": mean_sd([d[c]["nontarget_rej"] for d in per_s]),
                }
                for c in conds
            }
        summary[f"replay_{mode}"] = rep_out

    out_path = ROOT / "full_summary_protocol_3seed_20261201.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED: {out_path}")

    # Compact printable tables
    def fmt(stat):
        return f"{stat['mean']:.2f}±{stat['sd']:.2f}"

    print("\n=== [1] CLEAN + STRATIFIED NATIVE / LOW / BOUNDARY / ENTRY (3-seed mean±SD) ===")
    for cond in ["clean", "attack", "low", "boundary", "entry"]:
        print(f"\n-- {cond} --")
        for m, d in summary[cond].items():
            if cond == "clean":
                print(f"  {m:13s} ACC={fmt(d['ACC'])}  BenRej={fmt(d['BenRej'])}  Ret={fmt(d['Ret'])}")
            else:
                print(f"  {m:13s} ACC={fmt(d['ACC'])}  ASR={fmt(d['ASR'])}  MalRej={fmt(d['MalRej'])}  BenRej={fmt(d['BenRej'])}  (ASR vals={d['ASR']['values']})")

    print("\n=== [2] MIXED_2x2 ORTHOGONAL PROBE (3-seed mean±SD) ===")
    for m, d in summary["mixed_2x2"].items():
        print(f"  {m:13s} Ben1.5={fmt(d['Ben-1.5'])} Mal1.5={fmt(d['Mal-1.5'])} Ben0.6={fmt(d['Ben-0.6'])} Mal0.6={fmt(d['Mal-0.6'])} BenRef={fmt(d['Ben-Ref'])} Ret={fmt(d['Ret'])} ACC={fmt(d['ACC'])} ASR={fmt(d['ASR'])}")

    print("\n=== [3] QUANTITY_CLEAN (3-seed mean±SD) ===")
    for m, d in summary["quantity_clean"].items():
        r = d["rates"]
        print(f"  {m:13s} n200={fmt(r['200'])} n400={fmt(r['400'])} n600={fmt(r['600'])} n800={fmt(r['800'])} | gap={fmt(d['gap'])} ratio={d['ratio']['mean']:.3f}±{d['ratio']['sd']:.3f} ACC={fmt(d['ACC'])}")

    print("\n=== [4] RADIUS REPLAY (target_rej %, 3-seed mean±SD) ===")
    for mode in ["attack", "clean"]:
        print(f"\n-- replay_{mode} --")
        for m, conds in summary[f"replay_{mode}"].items():
            parts = [f"{c}:{fmt(v['target_rej'])}" for c, v in conds.items()]
            print(f"  {m:13s} " + " | ".join(parts))


if __name__ == "__main__":
    main()
