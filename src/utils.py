import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def normalize_embeddings(mat):
    # mat: (n, d) np.ndarray or torch.Tensor
    import numpy as np
    if isinstance(mat, torch.Tensor):
        mat = mat.detach().cpu().numpy()
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms


def mmr_rerank(query_vec, cand_vecs, cand_ids, k=6, lambda_mult=0.5):
    """Maximum Marginal Relevance reranking (cosine space, inputs already L2-normalized)
    query_vec: (d,)
    cand_vecs: (N, d)
    cand_ids: list[str or int]
    returns selected indices list
    """
    import numpy as np
    selected, rest = [], list(range(len(cand_ids)))
    if len(rest) <= k:
        return rest
    query_vec = query_vec.reshape(1, -1)
    sim_to_q = (cand_vecs @ query_vec.T).reshape(-1)
    while len(selected) < k and rest:
        if not selected:
            i = int(np.argmax(sim_to_q[rest]))
            selected.append(rest[i])
            rest.pop(i)
        else:
            sel_vecs = cand_vecs[selected]
            # diversity term: max similarity to any selected
            div = (cand_vecs[rest] @ sel_vecs.T).max(axis=1)
            score = lambda_mult * sim_to_q[rest] - (1 - lambda_mult) * div
            i = int(np.argmax(score))
            selected.append(rest[i])
            rest.pop(i)
    return selected


def clean_short_answer(text: str) -> str:
    if not text:
        return text
    t = text.strip().strip('"\'\'\u300a\u300b')
    # 保留短片段，更利于 EM
    if len(t) > 256:
        t = t[:256]
    return t
