import argparse
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from .utils import ensure_dir, normalize_embeddings


def load_all_paragraphs(dev_path: str):
    with open(dev_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    paras = []
    for article in raw["data"]:
        for para in article["paragraphs"]:
            text = para["context"].strip()
            if text:
                paras.append(text)
    # 去重
    uniq = list(dict.fromkeys(paras))
    return uniq


def sentencize(text: str):
    # 简单切句：按句号/问号/感叹号/分号/换行
    import re
    sents = re.split(r"(?<=[。！？；.!?;])\s+|\n+", text)
    return [s.strip() for s in sents if s.strip()]


def chunk_text(text: str, chunk_size: int = 256, overlap: int = 50):
    sents = sentencize(text)
    chunks, cur, cur_len = [], [], 0
    for s in sents:
        if cur_len + len(s) <= chunk_size or not cur:
            cur.append(s); cur_len += len(s)
        else:
            chunks.append(" ".join(cur))
            # overlap 回退
            back = []
            l = 0
            for ss in reversed(cur):
                if l + len(ss) < overlap:
                    back.append(ss); l += len(ss)
                else:
                    break
            cur = list(reversed(back)) + [s]
            cur_len = sum(len(x) for x in cur)
    if cur:
        chunks.append(" ".join(cur))
    return [c.strip() for c in chunks if c.strip()]


def build_index(texts, index_dir: str, model_name: str = "BAAI/bge-large-en-v1.5", device: str = "cuda"):
    ensure_dir(index_dir)
    model = SentenceTransformer(model_name, device=device)

    # 嵌入
    vecs = model.encode(texts, batch_size=1024, show_progress_bar=True, convert_to_numpy=True)
    vecs = normalize_embeddings(vecs)

    # 建 FAISS (cosine via inner product on normalized vectors)
    dim = vecs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vecs.astype(np.float32))

    faiss.write_index(index, str(Path(index_dir)/"faiss.index"))
    np.save(str(Path(index_dir)/"embeddings.npy"), vecs.astype(np.float32))

    with open(Path(index_dir)/"chunks.jsonl", 'w', encoding='utf-8') as f:
        for i, txt in enumerate(texts):
            f.write(json.dumps({"id": i, "text": txt}, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev_file", type=str, default="dev-v1.1.json")
    parser.add_argument("--index_dir", type=str, default="index")
    parser.add_argument("--retriever_model", type=str, default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--chunk_size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=80)
    parser.add_argument("--device", type=str, default="cuda", help="Device to use: cuda, cpu, or auto")
    args = parser.parse_args()

    print(f"[Info] Loading paragraphs from {args.dev_file} ...")
    paras = load_all_paragraphs(args.dev_file)

    print("[Info] Chunking ...")
    all_chunks = []
    for p in tqdm(paras, desc="Chunking"):
        all_chunks.extend(chunk_text(p, chunk_size=args.chunk_size, overlap=args.overlap))

    # 二次去重（简单）
    all_chunks = list(dict.fromkeys(all_chunks))
    print(f"[Info] Total chunks: {len(all_chunks)}")

    print("[Info] Building FAISS index ...")
    build_index(all_chunks, args.index_dir, model_name=args.retriever_model, device=args.device)
    print(f"[Done] Index saved to {args.index_dir}")


if __name__ == "__main__":
    main()
