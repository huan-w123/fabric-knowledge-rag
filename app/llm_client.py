"""
共享LLM客户端 — 单例 + 超时 + 重试 + 熔断
"""
import time
import threading
import httpx
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from app.config import settings

_client: AsyncOpenAI | None = None

# 熔断器状态
_CB_FAILURES = 0
_CB_OPEN_UNTIL = 0.0
_CB_LOCK = threading.Lock()
CB_THRESHOLD = 3        # 连续失败N次后熔断
CB_TIMEOUT = 30         # 熔断30秒后半开
CB_HALF_OPEN_LIMIT = 1  # 半开状态允许1个请求试探


class CircuitBreakerOpen(Exception):
    """熔断器打开, 拒绝请求"""
    pass


def get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=httpx.Timeout(30.0, connect=5.0),
            max_retries=1,
        )
    return _client


def cb_check():
    """请求前检查熔断器状态"""
    global _CB_FAILURES, _CB_OPEN_UNTIL
    with _CB_LOCK:
        now = time.time()
        if _CB_FAILURES >= CB_THRESHOLD:
            if now < _CB_OPEN_UNTIL:
                raise CircuitBreakerOpen(
                    f"熔断器打开 ({_CB_FAILURES}次连续失败, {_CB_OPEN_UNTIL-now:.0f}s后恢复)")
            # 半开状态: 允许试探, 将计数降到 threshold-1
            _CB_FAILURES = CB_THRESHOLD - 1


def cb_success():
    """请求成功后重置熔断器"""
    global _CB_FAILURES, _CB_OPEN_UNTIL
    with _CB_LOCK:
        _CB_FAILURES = 0
        _CB_OPEN_UNTIL = 0.0


def cb_failure():
    """请求失败后累加计数, 达到阈值则打开熔断"""
    global _CB_FAILURES, _CB_OPEN_UNTIL
    with _CB_LOCK:
        _CB_FAILURES += 1
        if _CB_FAILURES >= CB_THRESHOLD:
            _CB_OPEN_UNTIL = time.time() + CB_TIMEOUT


# 预配置的重试装饰器
llm_retry = retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError,
                                    httpx.RemoteProtocolError)),
    reraise=True,
)
