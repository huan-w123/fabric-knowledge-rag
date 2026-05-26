import os
import uuid
import jieba
import logging
from logging.handlers import RotatingFileHandler
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from app.config import settings
from app.schemas.models import ChatRequest, SearchRequest, EvaluateRequest, ChatResponse, ErrorResponse
from app.router.intent import classify_intent

# ── 日志配置 ──
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

logger = logging.getLogger("fabric")
logger.setLevel(logging.INFO)

# 文件: 轮转, 单文件10MB, 保留5个
fh = RotatingFileHandler(
    os.path.join(LOG_DIR, "app.log"),
    maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
)
fh.setFormatter(logging.Formatter(
    "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
))
logger.addHandler(fh)

# 控制台
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(levelname)-5s | %(message)s"))
logger.addHandler(ch)
from app.chains.rag_chain import RAGChain
from app.chains.cost_chain import CostChain
from app.retrieval.cache import CacheManager
from app.retrieval.hyde import HyDEEngine
from app.retrieval.reranker import Reranker
from app.embedding.bge_m3 import BGEM3Embedding
from app.storage.redis_store import RedisConversationStore
from app.storage.mysql_store import MySQLArchiveStore
from app.storage.conversation_manager import ConversationManager


class FabricRAGApp:
    def __init__(self):
        self.embedder: BGEM3Embedding | None = None
        self.reranker: Reranker | None = None
        self.hyde: HyDEEngine | None = None
        self.cache: CacheManager | None = None
        self.rag_chain: RAGChain | None = None
        self.cost_chain: CostChain | None = None
        self.conv_manager: ConversationManager | None = None


app_state = FabricRAGApp()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    jieba.initialize()  # 预热jieba分词词典

    app_state.embedder = BGEM3Embedding()
    app_state.reranker = Reranker()
    app_state.hyde = HyDEEngine()
    app_state.cache = CacheManager()

    # 预热模型 (避免首次请求卡顿)
    app_state.embedder._hybrid_embed_sync(["预热"])
    app_state.reranker.rerank_sync("预热", [("测试文档", {})], top_k=1)
    logger.info("模型预热完成")
    logger.info(f"LLM: {settings.llm_model} @ {settings.llm_base_url}")
    logger.info(f"向量库: {settings.vector_store_path}")
    redis_store = RedisConversationStore(
        redis_url=settings.redis_url,
        max_rounds=settings.redis_max_rounds,
        similarity_threshold=settings.redis_similarity_threshold,
        similarity_top_k=settings.redis_similarity_top_k,
    )
    mysql_store = MySQLArchiveStore(
        host=settings.mysql_host, port=settings.mysql_port,
        user=settings.mysql_user, password=settings.mysql_password,
        database=settings.mysql_database, pool_size=settings.mysql_pool_size,
    )
    app_state.conv_manager = ConversationManager(redis_store, mysql_store)
    await app_state.conv_manager.connect()

    app_state.rag_chain = RAGChain(
        app_state.embedder, app_state.reranker,
        app_state.hyde, app_state.cache,
        conv_manager=app_state.conv_manager,
    )
    app_state.cost_chain = CostChain()
    yield
    # Shutdown
    app_state.cache.close()
    await app_state.conv_manager.disconnect()


app = FastAPI(
    title="服装面料RAG系统",
    description="智能面料知识问答与成本估算系统",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 全局异常捕获 ──
@app.middleware("http")
async def log_exceptions(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as e:
        logger.exception(f"未捕获异常 | {request.method} {request.url.path} | {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "detail": "服务器内部错误，请查看日志"}
        )


@app.get("/health")
async def health():
    storage_health = {}
    if app_state.conv_manager:
        storage_health = await app_state.conv_manager.health_check()
    return {"status": "ok", "storage": storage_health}


@app.post("/chat")
async def chat(req: ChatRequest):
    intent = await classify_intent(req.query)
    user_id = req.user_id or "anonymous"
    session_id = req.session_id or str(uuid.uuid4())[:12]
    logger.info(f"[chat] intent={intent} user={user_id} q={req.query[:50]}")

    if intent == "supplier":
        async def generate():
            yield {"event": "token", "data": (
                "关于供应商和采购渠道的问题，小布目前主要负责面料知识咨询哦。\n\n"
                "如果您需要对接面料供应商、询价或采购面料，可以通过以下方式联系我们的专业团队：\n\n"
                "- 联系客服\n"
                "- 客服微信：fabric_support\n"
                "- 客服邮箱：support@fabric-rag.com\n"
                "- 工作时间：周一至周五 9:00-18:00\n\n"
                "或者您可以告诉我具体的面料需求，小布可以先帮您整理一份面料参数方案，方便您后续和供应商沟通！"
            )}
            yield {"event": "done", "data": ""}
        return EventSourceResponse(generate())

    if intent == "general_chat":
        async def generate():
            async for chunk in app_state.rag_chain.direct_chat(req.query, req.history):
                yield chunk
        return EventSourceResponse(generate())

    # 专业问题走RAG链路 (含历史匹配 + 智能HyDE跳过 + 多层存储)
    async def generate():
        async for chunk in app_state.rag_chain.generate(
            req.query, req.history,
            user_id=user_id, session_id=session_id,
        ):
            yield chunk
    return EventSourceResponse(generate())


@app.post("/search")
async def search(req: SearchRequest):
    price_range = None
    if req.price_min is not None or req.price_max is not None:
        price_range = (req.price_min or 0, req.price_max or float("inf"))
    weight_range = None
    if req.weight_min is not None or req.weight_max is not None:
        weight_range = (req.weight_min or 0, req.weight_max or float("inf"))
    if req.weight_range is not None:
        weight_range = req.weight_range

    results = await app_state.rag_chain.search_only(
        req.query,
        top_k=req.top_k,
        category=req.category,
        season=req.season,
        supplier=req.supplier,
        price_range=price_range,
        weight_range=weight_range,
        features=req.features,
        source=req.source,
        fabric_type=req.fabric_type,
    )
    return {"results": results}


@app.post("/evaluate")
async def evaluate(req: EvaluateRequest):
    async def generate():
        async for chunk in app_state.cost_chain.generate(req.query):
            yield chunk
    return EventSourceResponse(generate())
