import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm

from src.rag import RAGPipeline
from src.utils import set_seed


def load_squad_dev(dev_path: str):
    with open(dev_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    qa_items = []
    for article in raw["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                qa_items.append({
                    "id": qa["id"],
                    "question": qa["question"],
                    # 标准答案只用于报告/分析，不参与预测
                    "answers": [a["text"] for a in qa.get("answers", [])],
                    "context": context
                })
    return qa_items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev_file", type=str, default="dev-v1.1-528.json")
    parser.add_argument("--pred_file", type=str, default="predictions-ft-528.json")
    parser.add_argument("--index_dir", type=str, default="index_528")
    parser.add_argument("--retriever_model", type=str, default=os.environ.get("RETRIEVER_MODEL", "BAAI/bge-large-en-v1.5"))
    #parser.add_argument("--llm", type=str, default=os.environ.get("MODEL_NAME", "Qwen/Qwen2-7B-Instruct"))
    parser.add_argument("--device", type=str, default=os.environ.get("DEVICE", "auto"))
    parser.add_argument("--top_k", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    args = parser.parse_args()

    set_seed(args.seed)

    # 检查索引
    needed = [Path(args.index_dir)/"faiss.index", Path(args.index_dir)/"chunks.jsonl"]
    if not all(p.exists() for p in needed):
        raise FileNotFoundError(f"未找到索引文件，请先运行: python src/build_kb.py --dev_file {args.dev_file} --index_dir {args.index_dir}")

    print("[Info] Loading RAG pipeline ...")
    rag = RAGPipeline(
        index_dir=args.index_dir,
        retriever_model_name=args.retriever_model,
        top_k=args.top_k,
        device=args.device
    )

    print(f"[Info] Loading SQuAD dev from {args.dev_file} ...")
    items = load_squad_dev(args.dev_file)

    preds = {}
    for ex in tqdm(items, desc="Answering"):
        ans = rag.answer(ex["question"])  # 仅基于检索上下文作答
        preds[ex["id"]] = ans

    with open(args.pred_file, 'w', encoding='utf-8') as f:
        json.dump(preds, f, ensure_ascii=False)
    print(f"[Done] Saved predictions to {args.pred_file}")


if __name__ == "__main__":
    main()
