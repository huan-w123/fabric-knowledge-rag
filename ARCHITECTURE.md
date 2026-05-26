# 服装面料 RAG 系统 — 架构与技术栈

## 一、总览

```
┌──────────────────────────────────────────────────────────────────┐
│                         用户浏览器                                 │
│                    http://localhost:3000                          │
│                Next.js 16 + React 19 + Tailwind                   │
└──────────────────────────┬───────────────────────────────────────┘
                           │ SSE / JSON
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│                     FastAPI 后端 (port 8001)                      │
│                                                                  │
│  POST /chat  ←── SSE 流式问答 (含上下文历史)                       │
│  POST /search ←── 面料参数检索 (元数据筛选)                        │
│  POST /evaluate ←── 成本估算 (SSE流式)                            │
│  GET  /health ←── 健康检查 (含 Redis/MySQL 状态)                   │
└──────────────────────────┬───────────────────────────────────────┘
                           │
         ┌─────────────────┼─────────────────┐
         ▼                 ▼                  ▼
   ┌──────────┐    ┌──────────────┐    ┌──────────────┐
   │ 意图路由  │    │  多层存储      │    │  外部 API    │
   │ (规则优先) │    │              │    │              │
   └──────────┘    │ Redis (热层)  │    │ DeepSeek     │
                   │ MySQL (冷层)  │    │ DashScope    │
                   └──────────────┘    └──────────────┘
```

## 二、请求处理流程

```
POST /chat
  │
  ├─ 1. classify_intent (规则优先, 省 LLM 调用)
  │     ├─ supplier → 直接返回客服入口
  │     ├─ general_chat → LLM 闲聊模式 (友好语气)
  │     ├─ cost_estimate → 成本估算链
  │     └─ fabric_knowledge → RAG 链 ↓
  │
  ├─ 2. is_complex(query) ─ 复杂问题拆解原子子问题
  │     └─ should_rewrite(query) ─ 模糊问题 HyDE 改写
  │
  ├─ 3. 混合检索
  │     ├─ BGE-M3 dense (HNSW 1024维) 
  │     ├─ BGE-M3 sparse (词权重)
  │     └─ jieba 关键词加分
  │
  ├─ 4. 混合分数排序 → Top-5
  │
  ├─ 5. 上下文构建
  │     ├─ _clean_context (去MD标记/JSON)
  │     └─ 截断 300 字/篇
  │
  ├─ 6. LLM 生成 (带熔断)
  │     └─ _format_answer (排版清洗)
  │
  ├─ 7. 缓存回写
  │     ├─ L1: MD5 精确匹配
  │     └─ L2: jieba-BM25 相似匹配 (阈值>3.0)
  │
  └─ 8. SSE 流式输出 → 前端
```

## 三、技术栈

```
┌─────────────────────────────────────────────────┐
│                   前端                           │
├─────────────────────────────────────────────────┤
│ 框架:     Next.js 16 (App Router, Turbopack)     │
│ UI:       React 19 + Tailwind CSS v4             │
│ 组件:     shadcn/ui (50+ 组件)                    │
│ 渲染:     react-markdown (回答 Markdown 渲染)      │
│ 图标:     lucide-react                            │
│ 持久化:   localStorage (对话历史)                  │
│ 通信:     fetch + ReadableStream (SSE 流式)        │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│                   后端                           │
├─────────────────────────────────────────────────┤
│ 框架:     FastAPI + uvicorn (async)              │
│ LLM:      DeepSeek / DashScope (OpenAI 兼容)     │
│ Embedding: BGE-M3 (本地, 1024维, 稠密+稀疏)      │
│ Reranker:  BGE-Reranker-base (本地, Cross-Enc)   │
│ 向量库:   FAISS (HNSW + 内积相似度)               │
│ 分词:     jieba (中文 BM25 / 关键词提取)           │
│ 缓存:     L1 MD5 + L2 BM25Okapi (jieba分词)       │
│ 熔断:     Circuit Breaker (3次失败→30s熔断)       │
│ 存储:     Redis (会话) + MySQL (归档) [可选]       │
│ 流式:     sse-starlette (SSE 事件推送)            │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│                 模型层 (CPU)                     │
├─────────────────────────────────────────────────┤
│ BGE-M3:           ~2GB, 1024维, dense+sparse     │
│ BGE-Reranker:     ~1GB, Cross-Encoder            │
│ jieba:            ~50MB, 分词词典                 │
│ LLM (远程):       DeepSeek / DashScope API        │
└─────────────────────────────────────────────────┘
```

## 四、数据存储架构

```
┌────────────────────────────────────────┐
│          知识库 (FAISS + JSON)          │
├────────────────────────────────────────┤
│ 16 个 MD 文件 → 65 chunks              │
│ 1 个 JSON 数据集 → 100 条              │
│ ERP 物料数据 → 115 条                  │
│ 总计: 280 条向量记录                    │
│ 维度: 1024 (BGE-M3)                    │
│ 索引: IndexHNSWFlat (M=32, ef=64)      │
│ 度量: METRIC_INNER_PRODUCT             │
└────────────────────────────────────────┘

┌────────────────────────────────────────┐
│        对话存储 (Redis + MySQL) [可选]  │
├────────────────────────────────────────┤
│ Redis: 最近 20 轮 / 会话               │
│  - conv:{uid}:{sid}:rounds (List)      │
│  - 会话元数据 + BM25 相似匹配           │
│ MySQL: 归档 >20 轮 + 用户/高频QA        │
│ 降级: 不可用时系统正常运行              │
└────────────────────────────────────────┘
```

## 五、项目文件结构

```
fabric-rag-system/
├── app/                        # 后端核心
│   ├── main.py                 # FastAPI 入口 + lifespan
│   ├── config.py               # 全局配置 (pydantic-settings)
│   ├── llm_client.py           # LLM 客户端单例 + 熔断器
│   ├── chains/
│   │   ├── rag_chain.py        # RAG 主链 (检索+生成)
│   │   ├── cost_chain.py       # 成本估算链
│   │   └── prompts.py          # 所有 Prompt 模板
│   ├── retrieval/
│   │   ├── local_store.py      # FAISS 向量库 (HNSW)
│   │   ├── hyde.py             # HyDE 改写 + 复杂拆解
│   │   ├── reranker.py         # BGE-Reranker 重排
│   │   └── cache.py            # L1+L2 缓存 (jieba-BM25)
│   ├── embedding/
│   │   └── bge_m3.py           # BGE-M3 嵌入 (线程池)
│   ├── router/
│   │   └── intent.py           # 意图分类 (规则+LLM)
│   ├── storage/                # 多层存储 [可选]
│   │   ├── redis_store.py      # Redis 会话缓存
│   │   ├── mysql_store.py      # MySQL 归档
│   │   └── conversation_manager.py
│   └── schemas/
│       └── models.py           # Pydantic 请求模型
├── static/                     # 前端 Next.js
│   └── src/app/
│       ├── page.tsx            # 主聊天界面
│       ├── layout.tsx          # 布局
│       └── api/                # API 代理路由
├── data/
│   ├── knowledge_base/         # 16 个 MD + 1 个 JSON
│   ├── vector_store/           # FAISS 索引文件
│   ├── erp_materials.json      # 115 条物料
│   └── test_questions.json     # 50 条测试题
├── scripts/
│   ├── build_knowledge_base.py # 知识库构建
│   ├── eval_final.py           # 单轮评估
│   ├── eval_multi_turn.py      # 多轮评估
│   └── locustfile.py           # 压力测试
├── model/                      # 本地模型文件
│   ├── bge-m3/                 # BGE-M3
│   └── bge-reranker-base/      # BGE-Reranker
├── requirements.txt
├── CLAUDE.md
└── ARCHITECTURE.md
```

## 六、启动命令

```bash
# 后端
uvicorn app.main:app --host 0.0.0.0 --port 8001

# 前端
cd static && bun install && npx next dev -p 3000

# 压力测试
cd scripts && locust -f locustfile.py --host=http://localhost:8001
```
