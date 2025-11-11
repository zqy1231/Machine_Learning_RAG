from pathlib import Path
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from .utils import normalize_embeddings, mmr_rerank


class DenseRetriever:
    def __init__(self, index_dir: str, model_name: str = "BAAI/bge-large-en-v1.5", device: str = "cuda"):
        self.index_dir = Path(index_dir)
        self.model = SentenceTransformer(model_name, device=device)
        self.index = faiss.read_index(str(self.index_dir / "faiss.index"))
        # 载入 chunks 与其向量（可仅用索引检索，再在 Python 端做重排）
        self.chunks = []
        with open(self.index_dir / "chunks.jsonl", 'r', encoding='utf-8') as f:
            for line in f:
                self.chunks.append(json.loads(line))
        # 可选：载入缓存向量（非必需）
        emb_path = self.index_dir / "embeddings.npy"
        self.emb_matrix = np.load(emb_path) if emb_path.exists() else None

    def encode(self, texts):
        vecs = self.model.encode(texts, batch_size=51200, show_progress_bar=False, convert_to_numpy=True)
        vecs = normalize_embeddings(vecs)
        return vecs

    def search(self, query: str, top_k: int = 6, mmr: bool = True):
        qv = self.encode([query])[0]  # already L2-normalized
        D, I = self.index.search(qv.reshape(1, -1), max(top_k * 4, top_k))
        cand_ids = I[0].tolist()
        hits = [(idx, self.chunks[idx]["text"]) for idx in cand_ids if idx >= 0]
        if not hits:
            return []
        if mmr and self.emb_matrix is not None:
            sel = mmr_rerank(qv, self.emb_matrix[cand_ids], cand_ids, k=top_k, lambda_mult=0.6)
            hits = [hits[cand_ids.index(c)] for c in sel if c in cand_ids][:top_k]
        else:
            hits = hits[:top_k]
        return hits  # list[(chunk_idx, text)]
