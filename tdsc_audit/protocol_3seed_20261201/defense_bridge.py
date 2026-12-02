"""统一训练接口；保留防御本身的距离、筛选、裁剪和聚合规则。"""
import copy
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters


def aggregate(method, model, updates, sizes, owner=None):
    ids = list(updates)
    base = parameters_to_vector(model.parameters()).detach()
    if method == 'audit_filterfl':
        from filterfl_bridge import aggregate as run
        return run(model, updates, owner)
    if method == 'audit_peeler':
        from peeler_bridge import aggregate as run
        return run(model, updates, sizes, owner)
    if method == 'audit_freqfed':
        from scipy.fft import dctn
        from sklearn.metrics.pairwise import cosine_distances
        import hdbscan
        import math
        # 论文给出了二维 DCT 和低频三角区，未给出张量打包方式。
        # 公开实现约定：按参数注册顺序展平，末尾补零到最小正方形。
        side = math.ceil(math.sqrt(base.numel()))
        limit = side//2
        x, y = np.ogrid[:side, :side]
        mask = (x+y <= limit)
        vectors = []
        for i in ids:
            weight = (base+updates[i]).detach().cpu().numpy().astype(np.float64)
            matrix = np.pad(weight, (0,side*side-len(weight))).reshape(side,side)
            vectors.append(dctn(matrix, type=2, norm='ortho')[mask])
        distance = cosine_distances(np.stack(vectors))
        labels = hdbscan.HDBSCAN(min_cluster_size=len(ids)//2+1, min_samples=1,
                                allow_single_cluster=True, metric='precomputed').fit_predict(distance)
        clusters = [label for label in set(labels) if label >= 0]
        if not clusters:
            raise RuntimeError('FreqFed 未形成有效簇；不静默回退。')
        winner = max(clusters, key=lambda label: int(np.sum(labels==label)))
        keep = [i for i,label in zip(ids,labels) if label==winner]
        return torch.stack([updates[i] for i in keep]).mean(0), {
            'selected_ids':keep, 'labels':labels.tolist(), 'matrix_side':side,
            'implementation':'paper_reconstruction_explicit_packing_and_clustering',
            'dct':'II_orthonormal_full_model', 'low_frequency':'i+j<=floor(side/2)',
            'min_cluster_size':len(ids)//2+1, 'min_samples':1}
    if method == 'audit_multimetrics':
        from multimetrics_author import Multi_metrics
        # 作者代码在 CPU 上计算距离；模型副本也放在 CPU，避免占用十份显存。
        clients = []
        for i in ids:
            client = copy.deepcopy(model).cpu()
            if owner is not None: client.load_state_dict(owner.uploads[i])
            vector_to_parameters((base + updates[i]).detach().cpu().clone(), client.parameters())
            clients.append(client)
        defense = Multi_metrics(len(ids), 0)  # num_adv 在作者 Multi_metrics.exec 中未使用。
        with torch.no_grad():
            result, _ = defense.exec(clients, [sizes[i] for i in ids], ids, 'cpu')
        merged = parameters_to_vector(result[0].parameters()).detach().to(base.device)
        return merged - base, defense.audit_last
    if method == 'audit_flame':
        import hdbscan
        from sklearn.metrics.pairwise import cosine_distances
        # FLAME 论文 Algorithm 1：完整上传模型的余弦距离，更新范数裁剪。
        absolute = np.stack([(base + updates[i]).detach().cpu().numpy() for i in ids]).astype(np.float64)
        distance = cosine_distances(absolute)
        labels = hdbscan.HDBSCAN(min_cluster_size=len(ids)//2+1, min_samples=1,
                                allow_single_cluster=True, metric='precomputed').fit_predict(distance)
        keep = [j for j, label in enumerate(labels) if label >= 0]
        if not keep:
            raise RuntimeError('FLAME 未形成多数簇；不静默回退到全接收。')
        norms = np.array([updates[i].double().norm().item() for i in ids])
        bound = float(np.median(norms))
        merged = torch.stack([updates[ids[j]] * min(1., bound/max(norms[j], 1e-30)) for j in keep]).mean(0)
        # 原论文附录 IC 配置 lambda=0.001；标准差为 lambda*S，不乘逐层权重 std。
        merged = merged + torch.randn_like(merged) * (0.001 * bound)
        return merged, {'selected_ids':[ids[j] for j in keep], 'labels':labels.tolist(),
                        'clip_bound':bound, 'noise_lambda':0.001, 'noise_std':0.001*bound,
                        'implementation':'paper_Algorithm1_full_weights'}
    raise ValueError(method)
