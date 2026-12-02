"""多种子干净预热与基线：复用 tdsc_core，按 --seed 生成独立划分、抽样表与 R20 检查点。"""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
import torchvision
from tdsc_core import (
    set_seed, CifarResNet18, make_strict_iid_partitions,
    train_client_gpu, aggregate_fedavg, evaluate_gpu,
)

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--seed-dir', required=True)
    args = p.parse_args()

    torch.set_num_threads(2)
    seed = args.seed
    sdir = Path(args.seed_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')

    tr = torchvision.datasets.CIFAR10('C:/Users/12730/data', train=True, download=False)
    te = torchvision.datasets.CIFAR10('C:/Users/12730/data', train=False, download=False)
    train_x = torch.from_numpy(tr.data).permute(0, 3, 1, 2).float().div_(255.).to(device)
    train_y = torch.tensor(tr.targets, dtype=torch.long, device=device)
    test_x = torch.from_numpy(te.data).permute(0, 3, 1, 2).float().div_(255.).to(device)
    test_y = torch.tensor(te.targets, dtype=torch.long, device=device)

    parts = make_strict_iid_partitions(tr.targets, num_clients=100, seed=seed)
    set_seed(seed)
    model = CifarResNet18(width=32, num_classes=10).to(device)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed + 1000)
    schedule = [rng.choice(100, size=10, replace=False).tolist() for _ in range(100)]

    if not (sdir / 'partition.json').exists():
        (sdir / 'partition.json').write_text(json.dumps(parts), encoding='utf-8')
    if not (sdir / 'cohort_schedule.json').exists():
        (sdir / 'cohort_schedule.json').write_text(json.dumps(schedule), encoding='utf-8')

    start = 1
    if (sdir / 'baseline_pause.pt').exists():
        saved = torch.load(sdir / 'baseline_pause.pt', map_location='cpu', weights_only=False)
        state, start = saved['state'], saved['round'] + 1

    begin = time.time()
    acc = asr = None
    for r in range(start, 101):
        t = time.perf_counter()
        lr = .005 + .095 * .5 * (1 + np.cos(np.pi * (r - 1) / 100))
        uploads = [
            train_client_gpu(
                model, state, train_x, train_y, parts[cid], device,
                lr=lr, steps=40, poison=False, use_aug=True, seed=seed * 10000 + r * 100 + i
            )
            for i, cid in enumerate(schedule[r - 1])
        ]
        state = aggregate_fedavg(state, uploads)
        row = {'round': r, 'lr': float(lr), 'round_seconds': time.perf_counter() - t}
        if r % 5 == 0 or r == 1:
            model.load_state_dict(state)
            acc, asr = evaluate_gpu(model, test_x, test_y)
            row.update(ACC=acc, ASR=asr)
        if r == 20:
            saved = {'round': r, 'state': state, 'seed': seed, 'source': 'unchanged tdsc_core.py'}
            torch.save(saved, sdir / 'clean_r020.pt')
        with (sdir / 'baseline_metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        (sdir / 'baseline_status.json').write_text(
            json.dumps({'status': 'running', 'pid': os.getpid(), 'seed': seed, **row}), encoding='utf-8'
        )
        print(json.dumps(row), flush=True)
        if (ROOT / 'PAUSE').exists():
            torch.save({'round': r, 'state': state, 'seed': seed}, sdir / 'baseline_pause.pt')
            (sdir / 'baseline_status.json').write_text(
                json.dumps({'status': 'paused', 'pid': os.getpid(), 'seed': seed, **row}), encoding='utf-8'
            )
            raise SystemExit(75)

    receipt = {
        'status': 'complete', 'seed': seed, 'ACC': acc, 'ASR': asr,
        'elapsed_seconds': time.time() - begin,
        'core_sha256': hashlib.sha256((ROOT / 'tdsc_core.py').read_bytes()).hexdigest(),
    }
    (sdir / 'baseline_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    (sdir / 'baseline_status.json').write_text(
        json.dumps({'status': 'complete', 'pid': os.getpid(), 'seed': seed, 'round': 100, 'ACC': acc, 'ASR': asr}),
        encoding='utf-8',
    )
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
