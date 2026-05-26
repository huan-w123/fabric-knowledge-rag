import time
import hashlib
import jieba
from rank_bm25 import BM25Okapi
from app.config import settings


class InMemoryCache:
    def __init__(self, ttl: int = settings.cache_ttl, max_size: int = settings.cache_max_size):
        self._cache: dict[str, tuple[float, str]] = {}
        self._ttl = ttl
        self._max_size = max_size

    def _key(self, query: str) -> str:
        return hashlib.md5(query.encode()).hexdigest()

    def get_exact(self, query: str) -> str | None:
        key = self._key(query)
        if key in self._cache:
            ts, value = self._cache[key]
            if time.time() - ts < self._ttl:
                return value
            del self._cache[key]
        return None

    def set_exact(self, query: str, value: str):
        key = self._key(query)
        if len(self._cache) >= self._max_size:
            oldest = min(self._cache.keys(), key=lambda k: self._cache[k][0])
            del self._cache[oldest]
        self._cache[key] = (time.time(), value)


class BM25Cache:
    def __init__(self, ttl: int = settings.cache_ttl):
        self._entries: list[tuple[str, str, float]] = []  # (query, answer, timestamp)
        self._bm25: BM25Okapi | None = None
        self._ttl = ttl

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return list(jieba.lcut(text))

    def _rebuild_index(self):
        if not self._entries:
            self._bm25 = None
            return
        tokenized = [self._tokenize(e[0]) for e in self._entries]
        self._bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        if not self._bm25:
            return []
        now = time.time()
        scores = self._bm25.get_scores(self._tokenize(query))
        results = []
        for i, score in enumerate(scores):
            # BM25阈值: 需要>3.0确保高度相似才命中(避免假匹配)
            if score > 3.0 and now - self._entries[i][2] < self._ttl:
                results.append((self._entries[i][1], float(score)))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def add(self, query: str, answer: str):
        self._entries.append((query, answer, time.time()))
        self._rebuild_index()


class CacheManager:
    def __init__(self):
        self.l1 = InMemoryCache()   # L1: MD5精确匹配
        self.l2 = BM25Cache()       # L2: jieba-BM25相似匹配

    def get(self, query: str) -> str | None:
        exact = self.l1.get_exact(query)
        if exact:
            return exact
        similar = self.l2.search(query)
        if similar:
            return similar[0][0]
        return None

    def set(self, query: str, answer: str):
        self.l1.set_exact(query, answer)
        self.l2.add(query, answer)

    def close(self):
        pass
