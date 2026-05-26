# 服装面料 RAG 系统

基于 RAG（检索增强生成）的智能服装面料知识问答与成本估算系统。

## 快速启动

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 构建知识库（首次运行，约3分钟）
python scripts/build_knowledge_base.py

# 3. 启动后端
uvicorn app.main:app --host 0.0.0.0 --port 8001

# 4. 启动前端（可选）
cd static && bun install && npx next dev -p 3000
```

访问 `http://localhost:3000` 使用 Web 界面，或直接调用 `http://localhost:8001` 的 API。

## 可选：启动 Redis + MySQL（对话存储）

```bash
docker run -d --name fabric-redis -p 6379:6379 redis:7-alpine
docker run -d --name fabric-mysql -p 3306:3306 \
  -e MYSQL_ROOT_PASSWORD=fabric123 \
  -e MYSQL_DATABASE=fabric_rag \
  mysql:8.0
mysql -h127.0.0.1 -uroot -pfabric123 < app/storage/init_db.sql
```

Redis/MySQL 不可用时系统仍正常运行，仅对话归档和高频 QA 功能受影响。

## API 接口

### POST /chat — 面料知识问答（SSE 流式）

```json
{
  "query": "纯棉和涤纶的优缺点对比",
  "history": [
    {"role": "user", "content": "纯棉面料透气性怎么样"},
    {"role": "assistant", "content": "纯棉吸湿透气..."}
  ],
  "user_id": "user123",
  "session_id": "session_abc"
}
```

SSE 事件流：
```
event: status          → "正在检索面料知识库..."
event: token           → "纯棉吸湿透气，亲肤舒适..."
event: sources         → [{"content":"...", "metadata":{...}, "score":0.95}]
event: timing          → "4.1"
event: done            → ""
```

### POST /search — 面料参数检索

```json
{
  "query": "透气面料",
  "top_k": 10,
  "category": "功能性",
  "season": "春夏",
  "supplier": "鲁泰",
  "price_min": 0,
  "price_max": 50,
  "weight_min": 100,
  "weight_max": 300,
  "features": ["透气", "抗菌"],
  "source": "erp_materials"
}
```

响应：
```json
{
  "results": [
    {
      "content": "透气面料 (FAB-2024-0084) | 成分: 锦100%...",
      "metadata": {
        "source": "erp_materials",
        "category": "功能性",
        "supplier": "鲁泰",
        "price_per_meter": 18.5,
        "weight_gm2": 180,
        "features": ["透气", "抗菌"]
      },
      "score": 0.75
    }
  ]
}
```

### POST /evaluate — 成本估算（SSE 流式）

```json
{
  "query": "用纯棉府绸做1000件衬衫的面料成本大概多少"
}
```

### GET /health — 健康检查

```json
{
  "status": "ok",
  "storage": {"redis": true, "mysql": true}
}
```

## 架构

```
浏览器 ←SSE→ FastAPI ←─ 意图路由（规则 + LLM）
                      ├─ HyDE 改写 / 复杂问题拆解
                      ├─ BGE-M3 混合检索（HNSW dense + 词权重 sparse）
                      ├─ 混合分数排序 → Top-5
                      ├─ LLM 生成（DeepSeek / DashScope）
                      ├─ L1+L2 缓存（MD5 + jieba-BM25）
                      └─ Redis（热层）+ MySQL（冷层）
```

## 技术栈

| 层级 | 技术 |
|------|------|
| 前端 | Next.js 16 + React 19 + Tailwind + shadcn/ui |
| 后端 | FastAPI + uvicorn (async) |
| LLM | DeepSeek / DashScope 通义千问（OpenAI 兼容） |
| Embedding | BGE-M3 本地模型（1024维，dense+sparse） |
| 向量库 | FAISS (HNSW 索引，内积相似度) |
| 缓存 | L1 MD5 + L2 jieba-BM25 |
| 分词 | jieba |
| 熔断 | Circuit Breaker（3次失败→30s熔断） |
| 存储 | Redis + MySQL（可选，支持降级） |
| 压测 | Locust |

## 知识库

- 16 个 Markdown 知识文档（面料知识/工艺/标准/趋势）
- 1 个 JSON 数据集（100 条结构化面料问答）
- 115 条 ERP 物料数据（含供应商/价格/规格）
- 总计 **280 条**向量记录，1024 维

## 环境变量

所有配置支持 `FABRIC_` 前缀覆盖，见 `app/config.py`：

```bash
FABRIC_LLM_API_KEY=sk-xxx
FABRIC_LLM_BASE_URL=https://api.deepseek.com
FABRIC_LLM_MODEL=deepseek-chat
FABRIC_REDIS_URL=redis://localhost:6379/0
FABRIC_MYSQL_HOST=localhost
FABRIC_MYSQL_PASSWORD=fabric123
```

## 测试

```bash
# 单轮评估（50 题）
python scripts/eval_final.py

# 多轮对话评估（50 组）
python scripts/eval_multi_turn.py

# 压力测试
cd scripts && locust -f locustfile.py --host=http://localhost:8001
```

## 项目结构

```
├── app/
│   ├── main.py              # FastAPI 入口
│   ├── config.py            # 全局配置
│   ├── llm_client.py        # LLM 客户端 + 熔断
│   ├── chains/              # RAG 链 / 成本链 / Prompts
│   ├── retrieval/           # FAISS / HyDE / Reranker / Cache
│   ├── embedding/           # BGE-M3
│   ├── router/              # 意图分类
│   ├── storage/             # Redis + MySQL
│   └── schemas/             # Pydantic 模型
├── static/                  # Next.js 前端
├── data/
│   ├── knowledge_base/      # 面料知识 MD + JSON
│   ├── vector_store/        # FAISS 索引
│   └── erp_materials.json   # ERP 物料
├── scripts/                 # 构建/评估/压测脚本
├── model/                   # 本地 BGE 模型
├── requirements.txt
├── CLAUDE.md
├── ARCHITECTURE.md
└── README.md
```
