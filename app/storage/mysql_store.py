"""
MySQL 冷存储层: 用户/会话/对话归档 + 高频QA持久化
"""
import logging
from typing import Optional

import aiomysql

logger = logging.getLogger("fabric.storage.mysql")


class MySQLArchiveStore:
    """MySQL 冷层: 对话归档、用户权限、高频QA"""

    def __init__(self, host: str = "localhost", port: int = 3306,
                 user: str = "root", password: str = "",
                 database: str = "fabric_rag", pool_size: int = 4):
        self._cfg = {
            "host": host, "port": port, "user": user,
            "password": password, "db": database,
            "minsize": 1, "maxsize": pool_size,
            "autocommit": True, "charset": "utf8mb4",
        }
        self._pool: aiomysql.Pool | None = None

    # ── lifecycle ───────────────────────────────────────────

    async def connect(self) -> None:
        try:
            self._pool = await aiomysql.create_pool(**self._cfg)
            async with self._pool.acquire() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT 1")
            logger.info("MySQL connected: %s:%s/%s",
                        self._cfg["host"], self._cfg["port"], self._cfg["db"])
        except Exception as e:
            logger.warning("MySQL unavailable: %s (继续运行,无归档)", e)
            self._pool = None

    async def disconnect(self) -> None:
        if self._pool:
            self._pool.close()
            await self._pool.wait_closed()
            self._pool = None
            logger.info("MySQL disconnected")

    async def health_check(self) -> bool:
        if not self._pool:
            return False
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT 1")
            return True
        except Exception:
            return False

    def _enabled(self) -> bool:
        return self._pool is not None

    # ── users ───────────────────────────────────────────────

    async def upsert_user(self, user_id: str, username: str = "",
                          role: str = "viewer") -> None:
        if not self._enabled():
            return
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("""
                        INSERT INTO users (id, username, role)
                        VALUES (%s, %s, %s)
                        ON DUPLICATE KEY UPDATE
                            username = VALUES(username),
                            role = VALUES(role)
                    """, (user_id, username, role))
        except Exception as e:
            logger.warning("MySQL upsert_user error: %s", e)

    async def get_user(self, user_id: str) -> dict | None:
        if not self._enabled():
            return None
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor(aiomysql.DictCursor) as cur:
                    await cur.execute(
                        "SELECT id, username, role, created_at FROM users WHERE id=%s",
                        (user_id,))
                    return await cur.fetchone()
        except Exception as e:
            logger.warning("MySQL get_user error: %s", e)
            return None

    async def check_permission(self, user_id: str,
                                required_role: str = "viewer") -> bool:
        if not self._enabled():
            return True  # MySQL不可用时放行
        user = await self.get_user(user_id)
        if not user:
            return required_role == "viewer"
        roles = {"viewer": 0, "editor": 1, "admin": 2}
        return roles.get(user.get("role", "viewer"), 0) >= roles.get(required_role, 0)

    # ── sessions ────────────────────────────────────────────

    async def upsert_session(self, session_id: str, user_id: str,
                             title: str = "", round_count: int = 0) -> None:
        if not self._enabled():
            return
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("""
                        INSERT INTO sessions (id, user_id, title, round_count)
                        VALUES (%s, %s, %s, %s)
                        ON DUPLICATE KEY UPDATE
                            title = VALUES(title),
                            round_count = VALUES(round_count),
                            last_active_at = CURRENT_TIMESTAMP
                    """, (session_id, user_id, title, round_count))
        except Exception as e:
            logger.warning("MySQL upsert_session error: %s", e)

    async def get_session(self, session_id: str) -> dict | None:
        if not self._enabled():
            return None
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor(aiomysql.DictCursor) as cur:
                    await cur.execute(
                        "SELECT * FROM sessions WHERE id=%s", (session_id,))
                    return await cur.fetchone()
        except Exception as e:
            logger.warning("MySQL get_session error: %s", e)
            return None

    async def list_user_sessions(self, user_id: str,
                                  limit: int = 20) -> list[dict]:
        if not self._enabled():
            return []
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor(aiomysql.DictCursor) as cur:
                    await cur.execute(
                        "SELECT * FROM sessions WHERE user_id=%s "
                        "ORDER BY last_active_at DESC LIMIT %s",
                        (user_id, limit))
                    return await cur.fetchall()
        except Exception as e:
            logger.warning("MySQL list_sessions error: %s", e)
            return []

    # ── conversation rounds (archived) ─────────────────────

    async def insert_rounds(self, rounds: list[dict]) -> int:
        """批量归档对话轮次."""
        if not self._enabled() or not rounds:
            return 0
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor() as cur:
                    rows = []
                    for r in rounds:
                        rows.append((
                            r.get("session_id", ""),
                            r.get("user_id", ""),
                            r.get("round_index", 0),
                            r.get("q", ""),
                            r.get("a", ""),
                            r.get("query_hash", ""),
                            r.get("intent", ""),
                        ))
                    await cur.executemany("""
                        INSERT INTO conversation_rounds
                        (session_id, user_id, round_index, query, answer, query_hash, intent)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """, rows)
                    return cur.rowcount
        except Exception as e:
            logger.warning("MySQL insert_rounds error: %s", e)
            return 0

    async def get_archived_rounds(self, session_id: str,
                                   offset: int = 0, limit: int = 50) -> list[dict]:
        if not self._enabled():
            return []
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor(aiomysql.DictCursor) as cur:
                    await cur.execute(
                        "SELECT * FROM conversation_rounds WHERE session_id=%s "
                        "ORDER BY round_index ASC LIMIT %s OFFSET %s",
                        (session_id, limit, offset))
                    return await cur.fetchall()
        except Exception as e:
            logger.warning("MySQL get_archived error: %s", e)
            return []

    # ── high-frequency Q&A ──────────────────────────────────

    async def upsert_freq_qa(self, question_hash: str, question: str,
                              answer: str, frequency: int) -> None:
        if not self._enabled():
            return
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("""
                        INSERT INTO freq_qa (question_hash, question, answer, frequency)
                        VALUES (%s, %s, %s, %s)
                        ON DUPLICATE KEY UPDATE
                            question = VALUES(question),
                            answer = VALUES(answer),
                            frequency = VALUES(frequency),
                            last_asked_at = CURRENT_TIMESTAMP
                    """, (question_hash, question[:4000], answer[:10000], frequency))
        except Exception as e:
            logger.warning("MySQL upsert_freq_qa error: %s", e)

    async def get_top_freq_qa(self, min_frequency: int = 5,
                               limit: int = 50) -> list[dict]:
        if not self._enabled():
            return []
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor(aiomysql.DictCursor) as cur:
                    await cur.execute(
                        "SELECT * FROM freq_qa WHERE frequency >= %s "
                        "ORDER BY frequency DESC LIMIT %s",
                        (min_frequency, limit))
                    return await cur.fetchall()
        except Exception as e:
            logger.warning("MySQL get_top_freq error: %s", e)
            return []

    async def get_freq_qa(self, question_hash: str) -> dict | None:
        if not self._enabled():
            return None
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor(aiomysql.DictCursor) as cur:
                    await cur.execute(
                        "SELECT * FROM freq_qa WHERE question_hash=%s",
                        (question_hash,))
                    return await cur.fetchone()
        except Exception:
            return None
