import json
import os
import re
import numpy as np
import faiss
import jieba

from app.config import settings
from app.embedding.bge_m3 import BGEM3Embedding


HNSW_M = 32       # 每个节点的连接数(越高越精确,越占内存)
EF_SEARCH = 64    # 查询时的搜索深度
EF_CONSTRUCTION = 100  # 构建时的搜索深度


def _create_hnsw_index(dim: int) -> faiss.IndexHNSWFlat:
    index = faiss.IndexHNSWFlat(dim, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = EF_CONSTRUCTION
    index.hnsw.efSearch = EF_SEARCH
    return index


class LocalVectorStore:
    def __init__(self, embedder: BGEM3Embedding):
        self.embedder = embedder
        self.dim = settings.embedding_dim
        self.store_path = settings.vector_store_path
        os.makedirs(self.store_path, exist_ok=True)

        self._dense_index: faiss.Index | None = None
        self._documents: list[dict] = []  # {id, content, metadata, sparse_vec}

        self._load()

    def _load(self):
        index_path = os.path.join(self.store_path, "dense.index")
        docs_path = os.path.join(self.store_path, "documents.json")
        if os.path.exists(index_path):
            self._dense_index = faiss.read_index(index_path)
            # 恢复 HNSW 查询参数
            if hasattr(self._dense_index, 'hnsw'):
                self._dense_index.hnsw.efSearch = EF_SEARCH
        else:
            self._dense_index = _create_hnsw_index(self.dim)
        if os.path.exists(docs_path):
            with open(docs_path, "r", encoding="utf-8") as f:
                self._documents = json.load(f)

    def _save(self):
        if self._dense_index:
            faiss.write_index(self._dense_index, os.path.join(self.store_path, "dense.index"))
        with open(os.path.join(self.store_path, "documents.json"), "w", encoding="utf-8") as f:
            json.dump(self._documents, f, ensure_ascii=False, indent=2)

    async def add_documents(self, documents: list[dict]):
        texts = [doc["content"] for doc in documents]
        dense_vecs, sparse_vecs = await self.embedder.hybrid_embed(texts)
        dense_np = np.array(dense_vecs, dtype=np.float32)
        faiss.normalize_L2(dense_np)

        # 如果当前是Flat索引且文档量超过阈值, 迁移到HNSW
        if not hasattr(self._dense_index, 'hnsw') and len(self._documents) + len(documents) >= 50:
            old_vectors = np.zeros((len(self._documents), self.dim), dtype=np.float32)
            self._dense_index.reconstruct_n(0, len(self._documents), old_vectors)
            new_index = _create_hnsw_index(self.dim)
            new_index.add(old_vectors)
            self._dense_index = new_index

        self._dense_index.add(dense_np)

        for i, doc in enumerate(documents):
            raw = sparse_vecs[i]
            doc["sparse_vec"] = {str(k): float(v) for k, v in raw.items()} if raw else {}
            self._documents.append(doc)
        self._save()

    async def hybrid_search(self, query: str, top_k: int = 20,
                      category: str | None = None,
                      season: str | None = None,
                      supplier: str | None = None,
                      price_range: tuple[float, float] | None = None,
                      weight_range: tuple[float, float] | None = None,
                      features: list[str] | None = None,
                      source: str | None = None,
                      fabric_type: str | None = None,
                      ) -> list[tuple[str, dict, float]]:
        # 1. 稠密检索 (HNSW近似搜索, O(log n))
        d_vecs, s_vecs = await self.embedder.hybrid_embed([query])
        d_np = np.array(d_vecs, dtype=np.float32)
        faiss.normalize_L2(d_np)
        search_k = min(top_k * 15, len(self._documents) or 1)
        scores_d, indices = self._dense_index.search(d_np, search_k)
        # FAISS METRIC_INNER_PRODUCT + normalize_L2: 返回余弦相似度(0~1)

        # 2. 稀疏检索 (BGE-M3 lexical weights inner product) + 关键词匹配加分
        raw_qs = s_vecs[0]
        query_sparse = {str(k): float(v) for k, v in raw_qs.items()} if raw_qs else {}

        # 查询关键词 (用于文档精确匹配加分)
        query_tokens = set(jieba.lcut(query))
        kw_boost = 0.05  # 每个匹配关键词的加分

        candidates = []
        for i, idx in enumerate(indices[0]):
            if idx >= len(self._documents):
                continue
            doc = self._documents[idx]
            doc_sparse = doc.get("sparse_vec", {})
            common = set(query_sparse.keys()) & set(doc_sparse.keys())
            sparse_score = sum(query_sparse[k] * doc_sparse[k] for k in common)
            dense_score = float(scores_d[0][i])
            combined = settings.dense_weight * dense_score + settings.sparse_weight * sparse_score

            # 关键词匹配加分: 查询词在文档中精确出现则加分
            doc_text = doc.get("content", "")
            kw_matches = sum(1 for t in query_tokens if len(t) >= 2 and t in doc_text)
            combined += kw_matches * kw_boost

            candidates.append((idx, combined))

        candidates.sort(key=lambda x: x[1], reverse=True)

        # 3. 元数据过滤
        results = []
        for idx, score in candidates:
            meta = self._documents[idx].get("metadata", {})

            if category and meta.get("category", "") != category:
                continue
            if season and meta.get("season", "") != season:
                continue
            if supplier and meta.get("supplier", "") != supplier:
                continue
            if price_range:
                p = meta.get("price_per_meter")
                if p is not None and (p < price_range[0] or p > price_range[1]):
                    continue
            if weight_range:
                w = meta.get("weight_gm2")
                if w is not None and (w < weight_range[0] or w > weight_range[1]):
                    continue
            if features:
                doc_feats = meta.get("features", [])
                if not any(f in doc_feats for f in features):
                    continue
            if source and meta.get("source", "") != source:
                continue
            if fabric_type and meta.get("fabric_type", "") != fabric_type:
                continue

            results.append((self._documents[idx]["content"], meta, float(score)))
            if len(results) >= top_k:
                break

        return results

    def count(self) -> int:
        return len(self._documents)

    def clear(self):
        self._dense_index = _create_hnsw_index(self.dim)
        self._documents = []
        self._save()
