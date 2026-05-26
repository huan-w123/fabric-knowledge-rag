"""
Rerank模块 - 本地BGE-Reranker-base (Cross-Encoder)
通过线程池执行推理, 避免阻塞asyncio事件循环
"""
import asyncio
import threading
from pathlib import Path
from FlagEmbedding import FlagReranker

MODEL_PATH = "model/bge-reranker-base"

_reranker: FlagReranker | None = None
_reranker_lock = threading.Lock()


def _get_reranker() -> FlagReranker:
    global _reranker
    if _reranker is None:
        rp = Path(MODEL_PATH)
        if not rp.exists():
            raise FileNotFoundError(f"BGE-Reranker模型未找到: {MODEL_PATH}")
        _reranker = FlagReranker(str(rp.resolve()), use_fp16=False)
    return _reranker


def _compute_sync(query: str, documents: list[tuple[str, dict]], top_k: int) -> list[tuple[str, dict, float]]:
    """同步推理, 在线程池中执行"""
    with _reranker_lock:
        model = _get_reranker()
        pairs = [[query, doc[0]] for doc in documents]
        scores = model.compute_score(pairs, normalize=True)

    if isinstance(scores, float):
        scores = [scores]

    scored = []
    for i, (content, meta) in enumerate(documents):
        scored.append((content, meta, float(scores[i])))

    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:top_k]


class Reranker:
    def rerank_sync(self, query: str, documents: list[tuple[str, dict]], top_k: int = 5) -> list[tuple[str, dict, float]]:
        """同步重排 (用于预热)"""
        return _compute_sync(query, documents, top_k)

    async def rerank(self, query: str, documents: list[tuple[str, dict]], top_k: int = 5) -> list[tuple[str, dict, float]]:
        if not documents:
            return []
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _compute_sync, query, documents, top_k)
