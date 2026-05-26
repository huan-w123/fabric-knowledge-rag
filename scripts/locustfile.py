"""
服装面料RAG系统 —— 企业级压力测试

使用方法:
    cd scripts
    locust -f locustfile.py --host=http://localhost:8001

    然后打开浏览器: http://localhost:8089

测试场景:
    1. SearcherUser  — 面料参数检索 (高频, 轻量)
    2. ChatterUser   — 知识问答 SSE流式 (中频, 重量)
    3. EvaluatorUser — 成本估算 SSE流式 (低频, 重量)

关键指标:
    - RPS (每秒请求数)
    - P50/P95/P99 响应时间
    - 错误率
    - SSE流式的 TTFT (首字节时间)

企业压力测试典型流程:
    1. 阶梯加压 — 从10用户逐步增加到目标峰值, 找到系统拐点
    2. 峰值保持 — 在预期峰值负载下跑30分钟, 观察稳定性
    3. 极限测试 — 持续加压直到错误率>5%, 记录最大吞吐量
"""

import json
import time
import random
import logging

import httpx
from locust import HttpUser, task, between, events
from locust.runners import MasterRunner

logger = logging.getLogger("locust.stress")

# ============================================================
# 测试数据
# ============================================================

SEARCH_QUERIES = [
    {"query": "纯棉面料和涤纶有什么区别"},
    {"query": "夏季衬衫用什么面料好", "category": None},
    {"query": "防紫外线面料的原理是什么", "category": "功能性"},
    {"query": "棉织物价格在15元以内的有哪些", "category": "棉织物"},
    {"query": "鲁泰纺织的面料有哪些", "supplier": "鲁泰"},
    {"query": "竹纤维面料的特点"},
    {"query": "适合做冲锋衣的面料", "category": "功能性"},
    {"query": "天丝和莫代尔哪个好"},
    {"query": "针织面料适合做西装吗", "category": "针织"},
    {"query": "秋冬外套用什么克重范围"},
    {"query": "抗菌面料是怎么实现的", "category": "功能性"},
    {"query": "真丝面料怎么保养", "category": "丝织物"},
    {"query": "春夏季裙装面料推荐", "season": "春夏"},
    {"query": "麻织物的优缺点", "category": "麻织物"},
    {"query": "混纺面料有哪些常见配比", "category": "混纺"},
    {"query": "面料成本怎么算"},
    {"query": "环保面料有哪些认证标准"},
    {"query": "涤纶面料起球吗", "category": "涤纶"},
    {"query": "做运动服用什么面料透气"},
    {"query": "GB标准对面料色牢度的要求"},
]

CHAT_QUERIES = [
    "纯棉面料和涤纶面料各有什么优缺点？",
    "我想做一件夏季衬衫，帮我推荐几种合适的面料",
    "防紫外线的功能性面料是怎么实现的？",
    "比较一下天丝和莫代尔这两种再生纤维素纤维",
    "什么是面料的经纬密度，对品质有什么影响？",
]

COST_QUERIES = [
    "用纯棉府绸做1000件衬衫，面料成本大概多少？",
    "估算一下用锦纶66做500件冲锋衣的成本",
    "真丝双绉生产200条连衣裙的面料成本",
    "混纺面料做3000件T恤需要多少预算？",
    "请估算用毛呢面料做100套西装的成本",
]


# ============================================================
# 自定义事件 (SSE流式延迟统计)
# ============================================================

@events.init.add_listener
def on_locust_init(environment, **kwargs):
    """注册SSE流式专用指标"""
    if isinstance(environment.runner, MasterRunner):
        return
    # 扩展Web UI统计表, 增加TTFT和流式耗时
    environment.stats.clear_all()


def _do_search(client, query_data):
    """POST /search 非流式检索"""
    payload = {
        "query": query_data["query"],
        "top_k": 10,
    }
    for key in ("category", "season", "supplier"):
        if key in query_data and query_data[key]:
            payload[key] = query_data[key]

    start = time.monotonic()
    with client.post("/search", json=payload, catch_response=True) as resp:
        elapsed = time.monotonic() - start
        if resp.status_code == 200:
            data = resp.json()
            n = len(data.get("results", []))
            resp.success()
            return elapsed, n
        else:
            resp.failure(f"HTTP {resp.status_code}: {resp.text[:200]}")
            return elapsed, 0


def _do_chat_sse(client, query, timeout=120):
    """POST /chat SSE流式 — 测量 TTFT(首字时间) 和 总耗时"""
    payload = {"query": query, "history": []}
    ttft = None
    total_time = None
    token_count = 0
    current_event = None

    t0 = time.monotonic()
    try:
        with client.post("/chat", json=payload, stream=True, timeout=timeout, catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return time.monotonic() - t0, None, 0, f"HTTP {resp.status_code}"

            for line in resp.iter_lines(decode_unicode=True):
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                elif line.startswith("data:"):
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    if current_event == "token":
                        token_count += 1

            resp.success()
            total_time = time.monotonic() - t0
            return total_time, ttft, token_count, None
    except Exception as e:
        return time.monotonic() - t0, ttft, token_count, str(e)


def _do_evaluate_sse(client, query, timeout=120):
    """POST /evaluate SSE流式"""
    payload = {"query": query}
    ttft = None
    token_count = 0
    current_event = None

    t0 = time.monotonic()
    try:
        with client.post("/evaluate", json=payload, stream=True, timeout=timeout, catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return time.monotonic() - t0, None, 0, f"HTTP {resp.status_code}"

            for line in resp.iter_lines(decode_unicode=True):
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                elif line.startswith("data:"):
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    if current_event == "token":
                        token_count += 1

            resp.success()
            total_time = time.monotonic() - t0
            return total_time, ttft, token_count, None
    except Exception as e:
        return time.monotonic() - t0, ttft, token_count, str(e)


# ============================================================
# 用户行为模拟
# ============================================================

class SearcherUser(HttpUser):
    """
    检索型用户 — 高频轻量操作

    行为模式: 80% 普通搜索, 15% 带过滤搜索, 5% 健康检查
    思考间隔: 1~3秒 (模拟用户浏览结果)
    """
    weight = 5  # 占比最高, 模拟大多数用户
    wait_time = between(1, 3)

    @task(8)
    def simple_search(self):
        """普通关键词搜索"""
        qd = random.choice(SEARCH_QUERIES[:12])
        elapsed, n = _do_search(self.client, qd)
        if n >= 0:
            logger.debug(f"[search] {qd['query'][:20]}... → {n} results in {elapsed:.2f}s")

    @task(2)
    def filtered_search(self):
        """带元数据过滤的搜索"""
        qd = random.choice(SEARCH_QUERIES[12:])
        elapsed, n = _do_search(self.client, qd)
        if n >= 0:
            logger.debug(f"[search-f] category={qd.get('category')} → {n} results in {elapsed:.2f}s")

    @task(1)
    def health_check(self):
        """健康检查"""
        with self.client.get("/health", catch_response=True) as resp:
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                resp.success()
            else:
                resp.failure("health check failed")


class ChatterUser(HttpUser):
    """
    对话型用户 — 中频重量操作 (SSE流式, 走完整RAG链路)

    行为模式: 每次提问, 等待完整流式响应
    思考间隔: 5~10秒 (模拟用户阅读AI回答后思考下一个问题)
    """
    weight = 3
    wait_time = between(5, 10)

    @task
    def chat(self):
        """知识问答 (SSE流式)"""
        query = random.choice(CHAT_QUERIES)
        total, ttft, tokens, error = _do_chat_sse(self.client, query)

        if error:
            logger.error(f"[chat] FAIL: {query[:20]}... → {error}")
        else:
            logger.info(
                f"[chat] {query[:20]}... "
                f"TTFT={ttft:.2f}s total={total:.2f}s tokens={tokens}"
            )

        # 将自定义指标上报到Locust统计
        if ttft is not None:
            self.environment.events.request.fire(
                request_type="SSE-TTFT",
                name="/chat (first token)",
                response_time=int(ttft * 1000),
                response_length=0,
                exception=None,
                context={},
            )
        if total is not None:
            self.environment.events.request.fire(
                request_type="SSE-TOTAL",
                name="/chat (full stream)",
                response_time=int(total * 1000),
                response_length=0,
                exception=None,
                context={},
            )


class EvaluatorUser(HttpUser):
    """
    成本估算用户 — 低频重量操作 (SSE流式)

    行为模式: 偶尔进行成本估算
    思考间隔: 10~20秒 (模拟复杂的成本分析场景)
    """
    weight = 1
    wait_time = between(10, 20)

    @task
    def evaluate(self):
        """成本估算 (SSE流式)"""
        query = random.choice(COST_QUERIES)
        total, ttft, tokens, error = _do_evaluate_sse(self.client, query)

        if error:
            logger.error(f"[evaluate] FAIL: {query[:20]}... → {error}")
        else:
            logger.info(
                f"[evaluate] {query[:20]}... "
                f"TTFT={ttft:.2f}s total={total:.2f}s tokens={tokens}"
            )

        if ttft is not None:
            self.environment.events.request.fire(
                request_type="SSE-TTFT",
                name="/evaluate (first token)",
                response_time=int(ttft * 1000),
                response_length=0,
                exception=None,
                context={},
            )
        if total is not None:
            self.environment.events.request.fire(
                request_type="SSE-TOTAL",
                name="/evaluate (full stream)",
                response_time=int(total * 1000),
                response_length=0,
                exception=None,
                context={},
            )


class BurstUser(HttpUser):
    """
    突发流量用户 — 模拟秒杀/活动期间的瞬时高并发

    行为模式: 几乎不思考, 连续发请求
    仅在"峰值测试"模式下手动启用
    """
    weight = 0  # 默认禁用
    wait_time = between(0.1, 0.5)

    @task
    def burst_search(self):
        """密集搜索请求"""
        qd = random.choice(SEARCH_QUERIES)
        _do_search(self.client, qd)
