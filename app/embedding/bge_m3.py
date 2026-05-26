"""
Embedding模块 - 本地BGE-M3模型 (稠密+稀疏一-pass)
所有编码操作通过线程池执行, 避免阻塞asyncio事件循环。
使用线程锁序列化模型访问, 因为BGE-M3/PyTorch不支持并发推理。
内置查询缓存, 重复查询免推理(热点查询命中率高时可大幅降低延迟)。
"""
import asyncio
import threading
import time
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

MODEL_PATH = "model/bge-m3"
CACHE_TTL = 300  # 查询缓存有效期(秒)
CACHE_MAX_SIZE = 200

_model: BGEM3FlagModel | None = None
_model_lock = threading.Lock()

# query → (dense_list, sparse_dict, timestamp)
_query_cache: dict[str, tuple[list[list[float]], list[dict[int, float]], float]] = {}
_cache_lock = threading.Lock()


def _get_model() -> BGEM3FlagModel:
    global _model
    if _model is None:
        m3_path = Path(MODEL_PATH)
        if not m3_path.exists():
            raise FileNotFoundError(f"BGE-M3模型未找到: {MODEL_PATH}")
        _model = BGEM3FlagModel(str(m3_path.resolve()), use_fp16=False)
    return _model


def _cache_get(text: str):
    with _cache_lock:
        entry = _query_cache.get(text)
        if entry is None:
            return None
        dense, sparse, ts = entry
        if time.time() - ts > CACHE_TTL:
            del _query_cache[text]
            return None
        return dense, sparse


def _cache_set(text: str, dense, sparse):
    with _cache_lock:
        if len(_query_cache) >= CACHE_MAX_SIZE:
            # 清理过期项
            stale = [k for k, v in _query_cache.items() if time.time() - v[2] > CACHE_TTL]
            for k in stale:
                del _query_cache[k]
        if len(_query_cache) < CACHE_MAX_SIZE:
            _query_cache[text] = (dense, sparse, time.time())


class BGEM3Embedding:
    """BGE-M3 本地模型: 稠密(1024维) + 词权重稀疏, 一-pass编码"""

    def _dense_embed_sync(self, texts: list[str]) -> list[list[float]]:
        with _model_lock:
            model = _get_model()
            output = model.encode(
                texts, batch_size=12, max_length=512,
                return_dense=True, return_sparse=False, return_colbert_vecs=False
            )
        return output['dense_vecs'].tolist()

    def _sparse_embed_sync(self, texts: list[str]) -> list[dict[int, float]]:
        with _model_lock:
            model = _get_model()
            output = model.encode(
                texts, batch_size=12, max_length=512,
                return_dense=False, return_sparse=True, return_colbert_vecs=False
            )
        return output['lexical_weights']

    def _hybrid_embed_sync(self, texts: list[str]):
        # 仅对单条查询使用缓存(batch入库不走缓存)
        if len(texts) == 1:
            cached = _cache_get(texts[0])
            if cached is not None:
                return cached

        with _model_lock:
            model = _get_model()
            output = model.encode(
                texts, batch_size=12, max_length=512,
                return_dense=True, return_sparse=True, return_colbert_vecs=False
            )
        dense_list = output['dense_vecs'].tolist()
        sparse_list = output['lexical_weights']

        if len(texts) == 1:
            _cache_set(texts[0], dense_list, sparse_list)

        return dense_list, sparse_list

    async def dense_embed(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._dense_embed_sync, texts)

    async def sparse_embed(self, texts: list[str]) -> list[dict[int, float]]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._sparse_embed_sync, texts)

    async def hybrid_embed(self, texts: list[str]):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._hybrid_embed_sync, texts)
