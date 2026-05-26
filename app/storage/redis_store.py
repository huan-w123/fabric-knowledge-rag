"""
Redis 热存储层: 会话缓存 + jieba-BM25相似匹配 + 高频QA计数
"""
import json
import time
import hashlib
import logging
from typing import Optional

import redis.asyncio as aioredis
import jieba
from rank_bm25 import BM25Okapi

logger = logging.getLogger("fabric.storage.redis")


def _question_hash(text: str) -> str:
    return hashlib.md5("".join(text.split()).lower().encode()).hexdigest()


def _tokenize(text: str) -> list[str]:
    return [w for w in jieba.cut(text) if len(w.strip()) > 0]


class RedisConversationStore:
    """Redis 会话热层: 最近N轮对话 + BM25相似匹配 + 高频QA"""

    def __init__(self, redis_url: str, max_rounds: int = 20,
                 similarity_threshold: float = 1.0, similarity_top_k: int = 3):
        self._url = redis_url
        self._max_rounds = max_rounds
        self._sim_threshold = similarity_threshold
        self._sim_top_k = similarity_top_k
        self._client: aioredis.Redis | None = None

    # ── lifecycle ────────────────────────────────────────────

    async def connect(self) -> None:
        try:
            self._client = aioredis.from_url(self._url, decode_responses=True)
            await self._client.ping()
            logger.info("Redis connected: %s", self._url)
        except Exception as e:
            logger.warning("Redis unavailable: %s (继续运行,无会话缓存)", e)
            self._client = None

    async def disconnect(self) -> None:
        if self._client:
            await self._client.close()
            self._client = None
            logger.info("Redis disconnected")

    async def health_check(self) -> bool:
        if not self._client:
            return False
        try:
            await self._client.ping()
            return True
        except Exception:
            return False

    def _enabled(self) -> bool:
        return self._client is not None

    # ── helpers ──────────────────────────────────────────────

    @staticmethod
    def _round_key(user_id: str, session_id: str) -> str:
        return f"conv:{user_id}:{session_id}:rounds"

    @staticmethod
    def _meta_key(user_id: str, session_id: str) -> str:
        return f"conv:{user_id}:{session_id}:meta"

    # ── session management ───────────────────────────────────

    async def create_or_update_session(self, user_id: str, session_id: str,
                                       first_query: str = "") -> None:
        if not self._enabled():
            return
        try:
            meta_key = self._meta_key(user_id, session_id)
            exists = await self._client.exists(meta_key)
            if not exists:
                title = first_query[:80] if first_query else ""
                await self._client.hset(meta_key, mapping={
                    "created_at": str(time.time()),
                    "last_active": str(time.time()),
                    "round_count": "0",
                    "first_query": title,
                })
                await self._client.sadd(f"user:{user_id}:sessions", session_id)
            else:
                await self._client.hset(meta_key, "last_active", str(time.time()))
        except Exception as e:
            logger.warning("Redis session error: %s", e)

    async def get_session_meta(self, user_id: str, session_id: str) -> dict | None:
        if not self._enabled():
            return None
        try:
            return await self._client.hgetall(self._meta_key(user_id, session_id))
        except Exception as e:
            logger.warning("Redis get_meta error: %s", e)
            return None

    # ── conversation rounds ──────────────────────────────────

    async def add_round(self, user_id: str, session_id: str,
                        query: str, answer: str, intent: str = "") -> int:
        """RPUSH + LTRIM. 返回新轮次计数."""
        if not self._enabled():
            return 0
        try:
            entry = json.dumps({
                "q": query,
                "a": answer[:4000],  # Redis截断长回答
                "ts": time.time(),
                "intent": intent,
            }, ensure_ascii=False)

            key = self._round_key(user_id, session_id)
            pipe = self._client.pipeline()
            pipe.rpush(key, entry)
            pipe.ltrim(key, 0, self._max_rounds - 1)
            pipe.llen(key)
            results = await pipe.execute()
            count = results[2]

            await self._client.hset(self._meta_key(user_id, session_id),
                                    key="round_count", value=str(count))
            return count
        except Exception as e:
            logger.warning("Redis add_round error: %s", e)
            return 0

    async def get_rounds(self, user_id: str, session_id: str) -> list[dict]:
        """获取所有最近轮次."""
        if not self._enabled():
            return []
        try:
            items = await self._client.lrange(
                self._round_key(user_id, session_id), 0, -1)
            results = []
            for item in items:
                try:
                    results.append(json.loads(item))
                except json.JSONDecodeError:
                    continue
            return results
        except Exception as e:
            logger.warning("Redis get_rounds error: %s", e)
            return []

    async def pop_oldest_rounds(self, user_id: str, session_id: str,
                                keep: int) -> list[dict]:
        """原子化滑出超过keep的旧轮次 (Lua脚本), 返回被逐出的轮次列表."""
        if not self._enabled():
            return []

        lua_script = """
        local key = KEYS[1]
        local keep = tonumber(ARGV[1])
        local len = redis.call('LLEN', key)
        local excess = len - keep
        if excess <= 0 then return {} end
        local evicted = {}
        for i = 1, excess do
            local item = redis.call('LPOP', key)
            if item then table.insert(evicted, item) end
        end
        return evicted
        """
        try:
            evicted_raw = await self._client.eval(
                lua_script, 1, self._round_key(user_id, session_id), keep)
            results = []
            for item in evicted_raw:
                try:
                    results.append(json.loads(item))
                except json.JSONDecodeError:
                    continue
            return results
        except Exception as e:
            logger.warning("Redis pop_oldest error: %s", e)
            return []

    # ── BM25相似匹配 (jieba中文分词) ──────────────────────────

    async def find_similar(self, user_id: str, session_id: str,
                           query: str) -> list[dict]:
        """
        1. 从Redis获取最近轮次
        2. jieba分词构建BM25索引
        3. 评分当前query
        4. 返回匹配的 (score >= threshold)
        """
        if not self._enabled():
            return []

        try:
            rounds = await self.get_rounds(user_id, session_id)
            if len(rounds) < 2:
                return []

            questions = [r.get("q", "") for r in rounds]
            tokenized_qs = [_tokenize(q) for q in questions]
            tokenized_query = _tokenize(query)

            bm25 = BM25Okapi(tokenized_qs)
            scores = bm25.get_scores(tokenized_query)

            results = []
            for i, score in enumerate(scores):
                if score >= self._sim_threshold:
                    results.append({
                        "q": rounds[i].get("q", ""),
                        "a": rounds[i].get("a", ""),
                        "score": float(score),
                        "intent": rounds[i].get("intent", ""),
                    })
            results.sort(key=lambda x: x["score"], reverse=True)
            return results[:self._sim_top_k]
        except Exception as e:
            logger.warning("Redis BM25 error: %s", e)
            return []

    # ── 高频QA ───────────────────────────────────────────────

    async def increment_freq(self, question: str) -> int:
        """增加问题频次, 返回当前频次."""
        if not self._enabled():
            return 0
        try:
            qhash = _question_hash(question)
            return int(await self._client.zincrby("freq_qa:global", 1, qhash))
        except Exception as e:
            logger.warning("Redis freq_incr error: %s", e)
            return 0

    async def set_freq_qa_detail(self, question_hash: str, question: str,
                                  answer: str, frequency: int) -> None:
        if not self._enabled():
            return
        try:
            await self._client.hset(f"freq_qa:{question_hash}:detail", mapping={
                "question": question[:1000],
                "answer": answer[:4000],
                "frequency": str(frequency),
            })
        except Exception as e:
            logger.warning("Redis freq_detail error: %s", e)

    async def get_freq_qa_detail(self, question_hash: str) -> dict | None:
        if not self._enabled():
            return None
        try:
            return await self._client.hgetall(f"freq_qa:{question_hash}:detail")
        except Exception:
            return None

    async def get_top_freq_hashes(self, min_freq: int = 5,
                                   limit: int = 50) -> list[tuple[str, int]]:
        if not self._enabled():
            return []
        try:
            results = await self._client.zrevrangebyscore(
                "freq_qa:global", "+inf", min_freq,
                start=0, num=limit, withscores=True)
            return [(r[0], int(r[1])) for r in results]
        except Exception:
            return []

    # ── 用户信息 (Redis镜像) ─────────────────────────────────

    async def upsert_user(self, user_id: str, username: str = "",
                          role: str = "viewer") -> None:
        if not self._enabled():
            return
        try:
            await self._client.hset(f"user:{user_id}:info", mapping={
                "role": role,
                "username": username,
            })
        except Exception as e:
            logger.warning("Redis user_upsert error: %s", e)

    async def get_user(self, user_id: str) -> dict | None:
        if not self._enabled():
            return None
        try:
            return await self._client.hgetall(f"user:{user_id}:info")
        except Exception:
            return None
