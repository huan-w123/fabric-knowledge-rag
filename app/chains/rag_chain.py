import time
import re
import httpx
from app.llm_client import get_client, cb_check, cb_success, cb_failure, CircuitBreakerOpen


def _clean_context(doc: str) -> str:
    """清洗检索文档: 去除 Markdown 标记、表格、JSON，保留纯文本"""
    # 去标题标记
    doc = re.sub(r'^#{1,4}\s+', '', doc, flags=re.MULTILINE)
    # 去粗体/斜体
    doc = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', doc)
    # 去链接
    doc = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', doc)
    # 去行内代码
    doc = re.sub(r'`([^`]+)`', r'\1', doc)
    # 表格 → 保留文字部分
    doc = re.sub(r'\|[-:\s|]+\|', ' ', doc)
    doc = re.sub(r'\|', ' ', doc)
    # JSON/ERP 数据 → 提取关键字段
    doc = re.sub(r"\{'[^}]+'\}", ' ', doc)
    # ERP 物料格式 "名称 | 成分: ... | 规格: ..." → 空格分隔
    doc = doc.replace(' | ', '，')
    # 压缩多余空白
    doc = re.sub(r'\n{3,}', '\n\n', doc)
    doc = re.sub(r' {2,}', ' ', doc)
    return doc.strip()


import logging
logger = logging.getLogger("fabric.rag")


def _format_answer(text: str) -> str:
    """后处理: 去除粗体标记，确保换行清晰"""
    # 去粗体 **text** → text
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    # 章节标记前换行
    for marker in ['结论', '优点', '缺点', '要点', '对比', '总结', '建议', '参数', '场景', '注意']:
        text = re.sub(rf'(?<!\n){marker}', f'\n\n{marker}', text)
    # 列表项前换行
    text = re.sub(r'(?<!\n)-\s', '\n- ', text)
    # 清理多余空行
    text = re.sub(r'\n{4,}', '\n\n\n', text)
    return text.strip()
from app.config import settings
from app.chains.prompts import FABRIC_KNOWLEDGE_PROMPT, GENERAL_CHAT_PROMPT
from app.embedding.bge_m3 import BGEM3Embedding
from app.retrieval.local_store import LocalVectorStore
from app.retrieval.hyde import HyDEEngine, should_rewrite
from app.retrieval.reranker import Reranker
from app.retrieval.cache import CacheManager


class RAGChain:
    def __init__(self, embedder: BGEM3Embedding, reranker: Reranker,
                 hyde: HyDEEngine, cache: CacheManager,
                 conv_manager=None):  # ConversationManager | None
        self.store = LocalVectorStore(embedder)
        self.reranker = reranker
        self.hyde = hyde
        self.cache = cache
        self.conv = conv_manager

    async def search_only(self, query: str, top_k: int = 10,
                          category: str | None = None,
                          season: str | None = None,
                          supplier: str | None = None,
                          price_range: tuple | None = None,
                          weight_range: tuple | None = None,
                          features: list[str] | None = None,
                          source: str | None = None,
                          fabric_type: str | None = None,
                          ) -> list[dict]:
        results = await self.store.hybrid_search(
            query, top_k=top_k,
            category=category, season=season, supplier=supplier,
            price_range=price_range, weight_range=weight_range,
            features=features, source=source, fabric_type=fabric_type,
        )
        return [{"content": r[0], "metadata": r[1], "score": r[2]} for r in results]

    async def direct_chat(self, query: str, history: list[dict]):
        client = get_client()
        messages = [{"role": "system", "content": GENERAL_CHAT_PROMPT.format(query=query)}]
        for msg in history[-4:]:
            messages.append(msg)
        stream = await client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=0.7,
            max_tokens=300,
            stream=True,
        )
        full = ""
        async for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                full += delta.content
        yield {"event": "token", "data": full}
        yield {"event": "done", "data": ""}

    async def generate(self, query: str, history: list[dict],
                       user_id: str = "anonymous",
                       session_id: str | None = None):
        t_start = time.time()
        t_log = lambda tag: logger.debug(f"{tag}: {time.time()-t_start:.1f}s")

        # ── 0. 检查缓存 ──
        cached = self.cache.get(query)
        if cached:
            for char in cached:
                yield {"event": "token", "data": char}
            yield {"event": "done", "data": ""}
            return

        # ── 0.5 相似历史匹配 (Redis BM25) ──
        historical_context = ""
        if self.conv and session_id:
            user_id = user_id or "anonymous"
            hist = await self.conv.find_similar_context(user_id, session_id, query)
            if hist:
                historical_context = hist

        # ── 1. 查询改写 ──
        t_log("pre-hyde")
        if should_rewrite(query):
            rewritten = await self.hyde.rewrite(query)
        else:
            rewritten = [query]
        t_log("post-hyde")

        yield {"event": "status", "data": "正在检索面料知识库..."}

        # ── 2. 检索 ──
        all_results = []
        for q in rewritten[:3]:
            results = await self.store.hybrid_search(q, top_k=settings.top_k_retrieval)
            all_results.extend(results)
        t_log("post-search")

        # 去重
        seen = set()
        unique_results = []
        for r in all_results:
            key = (r[0][:80], r[1].get("source", ""))
            if key not in seen:
                seen.add(key)
                unique_results.append(r)

        # ── 3. 取 top-N (混合分数排序, 跳过Cross-Encoder省15s) ──
        sorted_results = sorted(unique_results, key=lambda x: x[2], reverse=True)
        top_docs = sorted_results[:settings.top_k_rerank]
        t_log("post-rank")

        # ── 4. 构建上下文 (清洗 Markdown + 截断) ──
        context_parts = []
        if historical_context:
            context_parts.append(historical_context)
        for content, meta, score in top_docs:
            cleaned = _clean_context(content)[:300]
            if cleaned:
                context_parts.append(cleaned)
        context = "\n\n".join(context_parts) if context_parts else "未检索到相关面料数据。"

        yield {"event": "status", "data": "正在生成回答..."}

        # ── 5. LLM生成 ──
        client = get_client()
        prompt = FABRIC_KNOWLEDGE_PROMPT.format(context=context, query=query)
        messages = [{"role": "system", "content": prompt}]
        for msg in history[-4:]:
            messages.append(msg)

        # ── 5. LLM生成 (带熔断) ──
        try:
            cb_check()
        except CircuitBreakerOpen as e:
            yield {"event": "token", "data": f"服务暂时不可用：{e}"}
            yield {"event": "done", "data": ""}
            return

        t_log("pre-llm")
        try:
            stream = await client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                temperature=settings.llm_temperature,
                max_tokens=600,
                stream=True,
                timeout=httpx.Timeout(25.0, connect=5.0),
            )

            full_answer = ""
            async for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    if not full_answer:
                        t_log("first-token")
                    full_answer += delta.content
            cb_success()
            t_log("post-llm")

            # 格式化后一次性发送
            formatted = _format_answer(full_answer)
            yield {"event": "token", "data": formatted}
        except Exception as e:
            cb_failure()
            raise

        # ── 6. 回写缓存 ──
        if full_answer:
            self.cache.set(query, _format_answer(full_answer))

        # ── 7. 存储到Redis+MySQL ──
        if self.conv and session_id:
            await self.conv.store_interaction(
                user_id, session_id, query, full_answer, intent="fabric_knowledge")

        # ── 8. 来源信息 ──
        elapsed = round(time.time() - t_start, 1)
        import json as _json
        sources = [{"content": c, "metadata": m, "score": s} for c, m, s in top_docs]
        yield {"event": "sources", "data": _json.dumps(sources, ensure_ascii=False)}
        yield {"event": "timing", "data": str(elapsed)}
        yield {"event": "done", "data": ""}
