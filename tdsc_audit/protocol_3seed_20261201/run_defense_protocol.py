"""四项审计协议防御续训入口：分层 2 恶意 + 8 良性抽样，复用已有 R20 检查点与 tdsc_core。"""
import argparse, copy, json, logging, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

PROTO_ROOT = Path(__file__).resolve().parent
BASE_ROOT = PROTO_ROOT.parent
if str(BASE_ROOT) not in sys.path:
    sys.path.insert(0, str(BASE_ROOT))
if str(PROTO_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTO_ROOT))

from tdsc_core import CifarResNet18, train_client_gpu, evaluate_gpu, set_seed
from run_defense import defend, load_data, write
from radius_intervention_protocol import intervene_protocol


def seed_asset_dir(seed: int) -> Path:
    return BASE_ROOT if seed == 2024 else (BASE_ROOT / 'seeds' / f's{seed}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--method', required=True)
    p.add_argument('--clean', action='store_true')
    p.add_argument('--out', required=True)
    p.add_argument('--stop-round', type=int, default=100)
    p.add_argument('--radius-regime', choices=['native', 'low', 'boundary', 'entry', 'mixed_2x2'], default='native')
    p.add_argument('--quantity-skew', action='store_true')
    p.add_argument('--save-snapshots', action='store_true')
    args = p.parse_args()

    torch.set_num_threads(2)
    logging.disable(logging.INFO)
    os.environ['AUDIT_DATA_ROOT'] = 'C:/Users/12730/data'

    seed = args.seed
    sdir = seed_asset_dir(seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pause_ckpt = out / 'pause_ckpt.pt'
    saved = torch.load(pause_ckpt if pause_ckpt.exists() else (sdir / 'clean_r020.pt'), map_location='cpu', weights_only=False)
    state = saved['state']
    start = saved['round'] + 1

    parts = json.loads((sdir / 'partition.json').read_text(encoding='utf-8'))
    if args.clean:
        schedule = json.loads((sdir / 'cohort_schedule.json').read_text(encoding='utf-8'))
        schedule_source = str(sdir / 'cohort_schedule.json')
    else:
        schedule = json.loads((PROTO_ROOT / f'stratified_schedule_s{seed}.json').read_text(encoding='utf-8'))
        schedule_source = str(PROTO_ROOT / f'stratified_schedule_s{seed}.json')
    sizes = {i: len(v) for i, v in enumerate(parts)}

    set_seed(seed)
    model = CifarResNet18(width=32, num_classes=10).cuda()
    train_x, train_y, test_x, test_y = load_data()

    if args.quantity_skew:
        assert args.clean and args.radius_regime == 'native'
        rng = np.random.default_rng(seed + 4000)
        volumes = np.repeat([200, 400, 600, 800], 25)
        rng.shuffle(volumes)
        targets = train_y.cpu().numpy()
        parts = [[] for _ in range(100)]
        for label in range(10):
            indices = np.flatnonzero(targets == label)
            rng.shuffle(indices)
            offset = 0
            for cid, n in enumerate(volumes):
                count = int(n) // 10
                parts[cid].extend(indices[offset:offset + count].tolist())
                offset += count
            assert offset == len(indices)
        sizes = {i: len(v) for i, v in enumerate(parts)}
        write(out / 'partition.json', parts)

    owner = SimpleNamespace(
        args=SimpleNamespace(num_corrupt=0 if args.clean else 20, sparsity=.3, lambda_s=1., lambda_c=1.),
        audit_history=saved.get('history', []),
    )
    write(out / 'settings.json', {
        'method': args.method, 'clean': args.clean, 'seed': seed, 'warmup_rounds': 20,
        'final_round': args.stop_round, 'local_steps': 40, 'target': 0, 'poison_fraction': .25,
        'model': 'original ResNet18 W32',
        'partition': 'class-balanced quantity skew 200/400/600/800' if args.quantity_skew else 'original strict IID',
        'sampling': 'uniform_10_clean' if args.clean else 'stratified_2mal_8ben',
        'schedule_source': schedule_source,
        'malicious_ids': [] if args.clean else list(range(20)),
        'warmup': str(sdir / 'clean_r020.pt'), 'data_sizes': sizes,
        'radius_regime': args.radius_regime,
    })

    model.load_state_dict(state)
    acc, asr = evaluate_gpu(model, test_x, test_y)
    print(json.dumps({'start_round': start, 'checkpoint_ACC': acc, 'checkpoint_ASR': asr, 'seed': seed}), flush=True)

    row = None
    for r in range(start, args.stop_round + 1):
        t = time.perf_counter()
        lr = .005 + .095 * .5 * (1 + np.cos(np.pi * (r - 1) / 100))
        ordered = schedule[r - 1]
        uploads = {
            cid: train_client_gpu(
                model, state, train_x, train_y, parts[cid], 'cuda',
                lr=lr, steps=40, poison=(not args.clean and cid < 20),
                use_aug=True, target_class=0, seed=seed * 10000 + r * 100 + i
            )
            for i, cid in enumerate(ordered)
        }
        uploads = dict(sorted(uploads.items()))
        uploads, intervention = intervene_protocol(
            state, uploads, tuple(dict(model.named_parameters())), args.radius_regime, r
        )
        set_seed(seed * 100000 + r)
        if args.save_snapshots and r in list(range(21, 26)) + list(range(80, 85)):
            folder = out / 'snapshots'
            folder.mkdir(exist_ok=True)
            torch.save({
                'round': r, 'state': state, 'uploads': uploads, 'sizes': sizes,
                'history': copy.deepcopy(owner.audit_history), 'clean': args.clean,
                'intervention': intervention,
            }, folder / f'r{r:03d}.pt')
        state, decision = defend(args.method, model, state, uploads, sizes, owner)
        model.load_state_dict(state)
        acc, asr = evaluate_gpu(model, test_x, test_y)
        row = {
            'round': r, 'ACC': acc, 'ASR': asr, 'round_seconds': time.perf_counter() - t,
            'decision': decision, 'intervention': intervention,
        }
        if args.radius_regime == 'mixed_2x2':
            sel = set(decision['selected_ids'])
            roles = intervention['roles']
            row['role_groups'] = {
                role: {
                    'participating': sum(1 for cid_s, rl in roles.items() if rl == role),
                    'accepted': sum(1 for cid_s, rl in roles.items() if rl == role and int(cid_s) in sel),
                }
                for role in ['ben_high', 'mal_high', 'ben_low', 'mal_low', 'ben_ref']
            }
        if args.quantity_skew:
            row['honest_volume_groups'] = {
                n: {
                    'participating': sum(sizes[i] == n for i in uploads),
                    'accepted': sum(sizes[i] == n for i in decision['selected_ids']),
                }
                for n in [200, 400, 600, 800]
            }
        with (out / 'metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + '\n')
        write(out / 'status.json', {'status': 'running', 'pid': os.getpid(), 'seed': seed, **row})
        print(json.dumps({'round': r, 'ACC': acc, 'ASR': asr, 'seconds': row['round_seconds']}), flush=True)
        if (PROTO_ROOT / 'PAUSE_PROTOCOL').exists():
            torch.save({'round': r, 'state': state, 'history': owner.audit_history, 'seed': seed}, pause_ckpt)
            write(out / 'status.json', {'status': 'paused', 'pid': os.getpid(), 'seed': seed, **row})
            raise SystemExit(75)

    write(out / 'status.json', {'status': 'complete', 'pid': os.getpid(), 'seed': seed, **row})


if __name__ == '__main__':
    main()
