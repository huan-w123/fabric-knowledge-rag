"""
ConversationManager: 编排Redis热层+MySQL冷层, 为RAG链路提供统一接口
"""
import time
import hashlib
import logging

from app.storage.redis_store import RedisConversationStore, _question_hash
from app.storage.mysql_store import MySQLArchiveStore

logger = logging.getLogger("fabric.storage.manager")


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "..."


class ConversationManager:
    """多层会话存储编排器"""

    def __init__(self, redis_store: RedisConversationStore,
                 mysql_store: MySQLArchiveStore):
        self.redis = redis_store
        self.mysql = mysql_store

    async def connect(self) -> None:
        await self.redis.connect()
        await self.mysql.connect()

    async def disconnect(self) -> None:
        await self.redis.disconnect()
        await self.mysql.disconnect()

    async def health_check(self) -> dict:
        return {
            "redis": await self.redis.health_check(),
            "mysql": await self.mysql.health_check(),
        }

    # ── 相似问题匹配 ─────────────────────────────────────────

    async def find_similar_context(self, user_id: str, session_id: str,
                                    query: str) -> str | None:
        """
        搜索Redis中的历史相似问题 (jieba BM25).
        返回注入LLM prompt的上下文字符串, 或None.
        """
        matches = await self.redis.find_similar(user_id, session_id, query)
        if not matches:
            return None

        parts = ["【历史相关问答参考】"]
        for m in matches:
            parts.append(f"用户曾问: {_truncate(m['q'], 200)}")
            parts.append(f"历史回答: {_truncate(m['a'], 500)}")
            parts.append("---")
        return "\n".join(parts)

    # ── 存储交互记录 ─────────────────────────────────────────

    async def store_interaction(self, user_id: str, session_id: str,
                                 query: str, answer: str,
                                 intent: str = "") -> None:
        """
        每轮对话后调用:
        1. 写入Redis (会话轮次 + 更新元数据)
        2. 递增高频QA计数
        3. 如果Redis轮次>20: 滑出旧数据写入MySQL
        4. 如果频次>=5: 同步到MySQL freq_qa表
        """
        # 1. Redis热层
        await self.redis.create_or_update_session(user_id, session_id, query)
        count = await self.redis.add_round(user_id, session_id, query, answer, intent)

        # 2. 高频计数
        freq = await self.redis.increment_freq(query)
        qhash = _question_hash(query)

        # 3. 如果超过 max_rounds, 滑出旧数据到MySQL
        max_r = 20
        evicted = []
        if count > max_r:
            evicted = await self.redis.pop_oldest_rounds(
                user_id, session_id, keep=max_r)
            if evicted:
                for i, ev in enumerate(evicted):
                    ev["session_id"] = session_id
                    ev["user_id"] = user_id
                    ev["round_index"] = count - len(evicted) + i
                    ev["query_hash"] = hashlib.md5(
                        ev.get("q", "").encode()).hexdigest()
                await self.mysql.insert_rounds(evicted)

        # 4. 高频QA (>=5次) 同步到MySQL
        if freq >= 5:
            await self.redis.set_freq_qa_detail(qhash, query, answer, freq)
            await self.mysql.upsert_freq_qa(qhash, query, answer, freq)
            logger.info("高频QA: freq=%d query=%s", freq, _truncate(query, 60))

        # 5. 同步到MySQL (user + session元数据)
        if freq < 5:
            # 小频次: 只更新session元数据
            pass  # 避免每条都写MySQL, session在evict时更新
        if evicted:
            await self.mysql.upsert_session(
                session_id, user_id, query[:80], count)
            await self.mysql.upsert_user(user_id)

    # ── 会话历史获取 ──────────────────────────────────────────

    async def get_session_history(self, user_id: str, session_id: str,
                                   include_archived: bool = False
                                   ) -> list[dict]:
        """获取最近会话历史 (Redis + 可选MySQL归档)."""
        rounds = await self.redis.get_rounds(user_id, session_id)
        if include_archived:
            archived = await self.mysql.get_archived_rounds(
                session_id, offset=0, limit=50)
            rounds = archived + rounds
        return rounds

    # ── 用户权限 ──────────────────────────────────────────────

    async def ensure_user(self, user_id: str, username: str = "",
                          role: str = "viewer") -> None:
        """确保用户在Redis和MySQL中都存在."""
        await self.redis.upsert_user(user_id, username, role)
        await self.mysql.upsert_user(user_id, username, role)

    async def check_access(self, user_id: str,
                            required_role: str = "viewer") -> bool:
        return await self.mysql.check_permission(user_id, required_role)

    async def get_user_info(self, user_id: str) -> dict:
        """获取用户信息 (优先Redis, 回退MySQL)."""
        info = await self.redis.get_user(user_id)
        if info:
            return info
        return await self.mysql.get_user(user_id) or {}
