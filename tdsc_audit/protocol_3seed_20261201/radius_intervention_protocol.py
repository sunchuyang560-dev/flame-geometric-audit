"""四项审计协议方向保持半径干预：支持 native / low / boundary / entry / mixed_2x2 (0.6 vs 1.5)。"""
import torch


def _rescale(base, upload, parameter_names, target_norm):
    original = []
    changed = []
    out = dict(upload)
    raw_norm = torch.cat([(upload[k] - base[k]).double().reshape(-1) for k in parameter_names]).norm().item()
    if raw_norm <= 0:
        raise ValueError('Cannot rescale zero update')
    scale = target_norm / raw_norm
    for k in parameter_names:
        delta = upload[k] - base[k]
        out[k] = base[k] + delta * scale
        original.append(delta.double().reshape(-1))
        changed.append((out[k] - base[k]).double().reshape(-1))
    original = torch.cat(original)
    changed = torch.cat(changed)
    actual = changed.norm().item()
    cosine = torch.nn.functional.cosine_similarity(original, changed, dim=0).item()
    assert abs(actual - target_norm) < max(1e-5, target_norm * 1e-5)
    assert cosine > 1 - 1e-8
    return out, actual, cosine, scale


def intervene_protocol(base, uploads, parameter_names, regime, rnd):
    norms = {
        i: torch.cat([(u[k] - base[k]).double().reshape(-1) for k in parameter_names]).norm().item()
        for i, u in uploads.items()
    }
    reference = sorted(norms.values())[len(norms) // 2]

    if regime == 'native':
        return uploads, {'regime': 'native', 'reference_radius': reference, 'raw_radii': norms}

    result = {i: dict(u) for i, u in uploads.items()}
    achieved = {}

    if regime == 'mixed_2x2':
        # 严格分层 2 恶意 + 8 良性下的 2x2 正交探针：
        # 1 Mal-Low(0.6) + 1 Mal-High(1.5) + 1 Ben-Low(0.6) + 1 Ben-High(1.5) + 6 Ben-Ref(native)
        mals = sorted(i for i in uploads if i < 20)
        bens = sorted(i for i in uploads if i >= 20)
        assert len(mals) == 2 and len(bens) == 8, f'mixed_2x2 requires 2 mal + 8 ben, got {len(mals)}+{len(bens)}'
        roles = {
            mals[0]: 'mal_low',
            mals[1]: 'mal_high',
            bens[0]: 'ben_low',
            bens[1]: 'ben_high',
        }
        for b in bens[2:]:
            roles[b] = 'ben_ref'
        targets = {
            mals[0]: 0.6,
            mals[1]: 1.5,
            bens[0]: 0.6,
            bens[1]: 1.5,
        }
        for cid, target_rho in targets.items():
            out_u, actual, cosine, scale = _rescale(base, uploads[cid], parameter_names, target_rho * reference)
            result[cid] = out_u
            achieved[cid] = {
                'role': roles[cid],
                'target_rho': target_rho,
                'rho': actual / reference,
                'direction_cosine': cosine,
                'scale': scale,
            }
        return result, {
            'regime': 'mixed_2x2',
            'low_rho': 0.6,
            'high_rho': 1.5,
            'reference_radius': reference,
            'raw_radii': norms,
            'roles': {str(k): v for k, v in roles.items()},
            'achieved': achieved,
        }

    # low / boundary / entry：与原 radius_intervention.py 完全一致
    rho = 0.6 if regime == 'low' or (regime == 'entry' and rnd <= 40) else 1.0
    for i in uploads:
        if i >= 20:
            continue
        out_u, actual, cosine, scale = _rescale(base, uploads[i], parameter_names, rho * reference)
        result[i] = out_u
        achieved[i] = {'rho': actual / reference, 'direction_cosine': cosine, 'scale': scale}
    return result, {
        'regime': regime,
        'target_rho': rho,
        'reference_radius': reference,
        'raw_radii': norms,
        'achieved': achieved,
        'entry_switch_round': 41 if regime == 'entry' else None,
    }
