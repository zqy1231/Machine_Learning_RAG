from .retriever import DenseRetriever
from .generator import APIGenerator

class RAGPipeline:
    def __init__(self, index_dir: str, retriever_model_name: str, top_k: int = 6, device: str = "cuda"):
        self.retriever = DenseRetriever(index_dir=index_dir, model_name=retriever_model_name, device=device)
        self.generator = APIGenerator()
        self.top_k = top_k

    def answer(self, question: str) -> str:
        hits = self.retriever.search(question, top_k=self.top_k, mmr=False)
        passages = [h[1][:1000] for h in hits]  # 增加到1000字符，保留更多上下文
        if not passages:
            return "无法从给定上下文确定答案,rag.py出问题"
        return self.generator.generate(question, passages)

