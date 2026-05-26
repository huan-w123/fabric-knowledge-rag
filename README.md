# 服装面料 RAG 系统

基于检索增强生成（RAG）的智能服装面料知识问答系统，支持面料参数检索、多轮对话、成本估算。

## 项目概述

服装面料行业知识分散、专业性强，传统搜索难以精准回答"克重 180g 的纯棉府绸适合做夏季衬衫吗"这类需要综合专业知识的问题。本系统通过 BGE-M3 向量检索 + DeepSeek/Qwen LLM，将 280 条目面料知识库与 ERP 物料数据结合，提供结构化的专业知识问答。

**核心能力**：面料知识问答 / 参数检索 / 成本估算 / 多轮对话 / 供应商客服引导

## 架构图

```
┌─────────────────────────────────────────────────────────┐
│                    浏览器 :3000                          │
│              Next.js 16 + React 19 + Tailwind            │
│              localStorage 持久化对话历史                   │
└──────────────────────┬──────────────────────────────────┘
                       │ SSE (流式) / JSON
                       ▼
┌─────────────────────────────────────────────────────────┐
│                  FastAPI :8001                           │
│                                                         │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
│  │ POST     │  │ POST     │  │ POST     │  GET /health │
│  │ /chat    │  │ /search  │  │ /evaluate│              │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘              │
│       │              │              │                    │
│       ▼              ▼              ▼                    │
│  ┌──────────────────────────────────────┐               │
│  │         意图路由 classify_intent       │               │
│  │  supplier / general_chat / cost / RAG │               │
│  └──────────────────────────────────────┘               │
│       │                                                  │
│       ▼                                                  │
│  ┌──────────────────────────────────────┐               │
│  │           RAG 链路                    │               │
│  │                                      │               │
│  │  is_complex? → 原子子问题拆解          │               │
│  │  should_rewrite? → HyDE 查询改写      │               │
│  │  hybrid_search → BGE-M3 混合检索      │               │
│  │  混合分数排序 → 上下文清洗 → LLM 生成  │               │
│  └──────────────────────────────────────┘               │
│       │                                                  │
│       ▼                                                  │
│  ┌──────────────────────────────────────┐               │
│  │         存储 & 缓存                    │               │
│  │  L1 MD5 + L2 jieba-BM25 缓存          │               │
│  │  Redis 20轮会话 + MySQL 归档 (可选)    │               │
│  │  熔断器 Circuit Breaker               │               │
│  └──────────────────────────────────────┘               │
└─────────────────────────────────────────────────────────┘
         │                    │
         ▼                    ▼
┌─────────────┐    ┌──────────────────┐
│ BGE-M3 本地  │    │  DeepSeek / Qwen  │
│ 1024维向量   │    │  (OpenAI 兼容API) │
│ dense+sparse │    │                   │
└─────────────┘    └──────────────────┘
```

## 路由规则

| 路由 | 意图 | 处理方式 |
|------|------|---------|
| `supplier` | 供应商/货源/联系方式 | 直接返回客服入口，不走 RAG |
| `general_chat` | 打招呼/闲聊/自我介绍 | LLM 客服模式，语气友好 |
| `cost_estimate` | 成本/价格/用量计算 | 成本估算链（检索 + 逐步计算） |
| `fabric_knowledge` | 面料知识/规格/工艺/标准 | 完整 RAG 链路 |

意图分类优先使用规则匹配（正则 + 关键词），仅 5% 的模糊查询需要 LLM 判断。

## 快速开始

### 环境要求

| 依赖 | 版本 |
|------|------|
| Python | ≥ 3.10 |
| Node.js | ≥ 18 (前端可选) |
| 内存 | ≥ 8GB (BGE-M3 + Reranker 约 3GB) |
| 磁盘 | ≥ 5GB (模型 + 知识库) |

### 1. 克隆项目

```bash
git clone https://github.com/huan-w123/fabric-knowledge-rag.git
cd fabric-knowledge-rag
```

### 2. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

### 3. 下载 BGE 模型 (可选：如已有模型文件跳过)

```bash
# 将 BGE-M3 和 BGE-Reranker-base 放入 model/ 目录
# model/bge-m3/          ← FlagEmbedding/BGE-M3
# model/bge-reranker-base/ ← FlagEmbedding/BGE-Reranker
```

### 4. 构建知识库

```bash
python scripts/build_knowledge_base.py
```

首次运行约 3 分钟，生成 `data/vector_store/` 下的 FAISS 索引。

### 5. 启动后端

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

### 6. 启动前端 (可选)

```bash
cd static
bun install          # 或 npm install
npx next dev -p 3000
```

打开 `http://localhost:3000`。

### 可选：Redis + MySQL

```bash
docker run -d --name fabric-redis -p 6379:6379 redis:7-alpine
docker run -d --name fabric-mysql -p 3306:3306 \
  -e MYSQL_ROOT_PASSWORD=fabric123 -e MYSQL_DATABASE=fabric_rag mysql:8.0
mysql -h127.0.0.1 -uroot -pfabric123 < app/storage/init_db.sql
```

存储不可用时系统正常降级运行。

## 项目结构

```
fabric-knowledge-rag/
├── app/
│   ├── main.py                 # FastAPI + lifespan + 全局异常中间件
│   ├── config.py               # 配置 (FABRIC_ 前缀环境变量)
│   ├── llm_client.py           # LLM 客户端单例 + 熔断器
│   ├── chains/
│   │   ├── rag_chain.py        # RAG 主链 (检索→生成→缓存)
│   │   ├── cost_chain.py       # 成本估算链
│   │   └── prompts.py          # 所有 Prompt 模板
│   ├── retrieval/
│   │   ├── local_store.py      # FAISS HNSW 向量库 + 混合检索
│   │   ├── hyde.py             # HyDE 改写 + 复杂问题拆解
│   │   ├── reranker.py         # BGE-Reranker Cross-Encoder
│   │   └── cache.py            # L1 MD5 + L2 jieba-BM25 缓存
│   ├── embedding/
│   │   └── bge_m3.py           # BGE-M3 dense+sparse 一-pass
│   ├── router/
│   │   └── intent.py           # 意图分类 (规则优先)
│   ├── storage/
│   │   ├── redis_store.py      # Redis 会话缓存 + BM25 匹配
│   │   ├── mysql_store.py      # MySQL 归档 + 高频QA
│   │   └── conversation_manager.py
│   └── schemas/
│       └── models.py           # Pydantic 请求模型
├── static/                     # Next.js 前端
│   └── src/app/
│       ├── page.tsx            # 主聊天界面
│       └── api/                # API 代理路由
├── data/
│   ├── knowledge_base/         # 16 MD + 1 JSON (280条目)
│   └── erp_materials.json      # 115条ERP物料
├── scripts/
│   ├── build_knowledge_base.py # 知识库构建
│   ├── eval_final.py           # 单轮评估 (50题)
│   ├── eval_multi_turn.py      # 多轮评估 (50组)
│   └── locustfile.py           # 压力测试
├── model/                      # 本地模型 (不提交git)
├── logs/                       # 日志 (app.log 轮转)
├── requirements.txt
├── README.md
├── ARCHITECTURE.md
└── CLAUDE.md
```

## API 示例

### POST /chat — 问答 (SSE 流式)

```bash
curl -X POST http://localhost:8001/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"纯棉和涤纶的优缺点对比","history":[],"user_id":"u1","session_id":"s1"}'
```

SSE 事件流：`status`→`token`→`timing`→`done`

### POST /search — 检索

```bash
curl -X POST http://localhost:8001/search \
  -H "Content-Type: application/json" \
  -d '{"query":"透气面料","top_k":5,"category":"功能性","season":"春夏","price_min":0,"price_max":50}'
```

```json
{"results":[{"content":"...","metadata":{"source":"erp_materials","price_per_meter":18.5},"score":0.75}]}
```

### POST /evaluate — 成本估算

```bash
curl -X POST http://localhost:8001/evaluate \
  -H "Content-Type: application/json" \
  -d '{"query":"1000件纯棉T恤的面料成本"}'
```

## 环境变量

所有配置通过 `FABRIC_` 前缀覆盖：

```bash
# LLM
FABRIC_LLM_API_KEY=sk-xxx
FABRIC_LLM_BASE_URL=https://api.deepseek.com
FABRIC_LLM_MODEL=deepseek-chat      # 或 qwen-turbo

# 检索
FABRIC_DENSE_WEIGHT=0.7
FABRIC_SPARSE_WEIGHT=0.3

# 存储 (可选)
FABRIC_REDIS_URL=redis://localhost:6379/0
FABRIC_MYSQL_HOST=localhost
FABRIC_MYSQL_PASSWORD=fabric123
```

## 预览

启动前端后访问 `http://localhost:3000`：

- 左侧：历史对话列表，支持新建/切换/删除会话，`localStorage` 持久化
- 中央：聊天界面，Markdown 渲染，SSE 流式输出
- 底部：输入框 + 快捷问题
- 响应中显示加载动画（正在分析/检索/生成）

---

**License**: MIT
