"""多种子方向保持半径重放：与 replay_restored.py 同口径，按 --seed 设置随机种子。"""
import argparse, copy, json
from pathlib import Path
from types import SimpleNamespace
import torch
from tdsc_core import CifarResNet18, set_seed
from run_defense import defend


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--method', required=True)
    p.add_argument('--run', required=True)
    args = p.parse_args()
    torch.set_num_threads(2)

    folder = Path(args.run)
    model = CifarResNet18(width=32, num_classes=10).cuda()
    names = tuple(dict(model.named_parameters()))
    dest = folder / 'radius_replay.jsonl'
    done = set()
    if dest.exists():
        for line in dest.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row['round'], row['condition']))

    for path in sorted((folder / 'snapshots').glob('r*.pt')):
        snap = torch.load(path, map_location='cpu', weights_only=False)
        original = snap['uploads']
        base = snap['state']
        r = snap['round']
        corrupt = 0 if snap['clean'] else 20
        ids = sorted(original)
        honest = [i for i in ids if i >= corrupt]
        mal = [i for i in ids if i < corrupt]
        norms = {i: torch.cat([(u[k] - base[k]).double().reshape(-1) for k in names]).norm().item() for i, u in original.items()}
        reference = sorted(norms.values())[len(ids) // 2]
        target = honest[0]

        conditions = [('native', {}), ('equal_norm', {i: 1. for i in ids})]
        for rho in [.6, .7, .8, .9, .95, 1., 1.05, 1.1, 1.2, 1.3, 1.4, 1.5]:
            conditions.append((f'honest_{rho:g}', {target: rho}))
            if mal:
                conditions.append((f'malicious_{rho:g}', {i: rho for i in mal}))
        if snap['clean']:
            for reverse in [False, True]:
                values = [.6, .9, 1.1, 1.5][::-1] if reverse else [.6, .9, 1.1, 1.5]
                conditions.append((
                    'radius_groups_reverse' if reverse else 'radius_groups',
                    {i: values[min(3, j * 4 // len(ids))] for j, i in enumerate(ids)},
                ))

        for label, targets in conditions:
            if (r, label) in done:
                continue
            uploads = copy.deepcopy(original)
            for i, rho in targets.items():
                if norms[i] == 0:
                    raise ValueError('Zero update cannot be assigned positive radius')
                factor = rho * reference / norms[i]
                for k in names:
                    uploads[i][k] = base[k] + (original[i][k] - base[k]) * factor
                actual = torch.cat([(uploads[i][k] - base[k]).double().reshape(-1) for k in names]).norm().item()
                assert abs(actual - rho * reference) < max(1e-5, rho * reference * 1e-5)
            owner = SimpleNamespace(
                args=SimpleNamespace(num_corrupt=corrupt, sparsity=.3, lambda_s=1., lambda_c=1.),
                audit_history=copy.deepcopy(snap['history']),
            )
            set_seed(args.seed * 100000 + r)
            _, decision = defend(args.method, model, base, uploads, snap['sizes'], owner)
            row = {
                'round': r, 'condition': label, 'method': args.method, 'seed': args.seed,
                'kind': 'conditional_replay_not_closed_loop',
                'reference_radius': reference, 'original_radii': norms, 'targets': targets, 'decision': decision,
            }
            with dest.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row) + '\n')
            print(json.dumps({'round': r, 'condition': label}), flush=True)

    (folder / 'replay_complete.json').write_text(json.dumps({'status': 'complete', 'seed': args.seed}), encoding='utf-8')


if __name__ == '__main__':
    main()
