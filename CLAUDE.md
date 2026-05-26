# 服装面料RAG系统

智能面料知识问答与成本估算系统。

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 启动 Redis + MySQL (Docker)
docker run -d --name fabric-redis -p 6379:6379 redis:7-alpine
docker run -d --name fabric-mysql -p 3306:3306 \
  -e MYSQL_ROOT_PASSWORD=fabric123 \
  -e MYSQL_DATABASE=fabric_rag \
  mysql:8.0
# 等待MySQL启动, 然后初始化表
mysql -h127.0.0.1 -uroot -pfabric123 < app/storage/init_db.sql

# 3. 启动API服务 (多worker)
uvicorn app.main:app --workers 4 --host 0.0.0.0 --port 8001

# 4. 压力测试
bash scripts/run_stress_test.sh quick
```

## API 接口

- `POST /chat` — 面料知识问答 (SSE流式)
  - 请求: `{"query": "...", "history": [], "user_id": "user1", "session_id": "abc"}`
  - user_id/session_id 用于多层会话存储
- `POST /search` — 面料参数检索 (支持category/season/supplier/价格范围/克重范围/特性过滤)
- `POST /evaluate` — 成本估算 (SSE流式)
- `GET /health` — 健康检查 (含 Redis/MySQL 连接状态)

## 架构

```
用户 → FastAPI
  ├─ 意图分类 (DeepSeek LLM)
  ├─ 智能HyDE (明确问题跳过改写, 省2-3s)
  ├─ Redis BM25相似匹配 (jieba分词) → 注入历史回答
  ├─ BGE-M3混合检索 (HNSW稠密 + 词权重稀疏)
  ├─ BGE-Reranker重排 (Cross-Encoder)
  ├─ DeepSeek LLM流式生成
  └─ 多层存储:
       ├─ Redis (最近20轮会话 + 相似匹配)
       └─ MySQL (归档 >20轮 + 用户/权限 + 高频QA)
```

## 存储架构

| 层 | 技术 | 容量 | 用途 |
|----|------|------|------|
| 热层 | Redis | 最近20轮/会话 | 会话缓存 + BM25相似匹配 |
| 冷层 | MySQL | 无限 | 对话归档 + 用户权限 + 高频QA |

Redis不可用时系统仍正常运行(无缓存/存储, 纯RAG模式)。
MySQL不可用时仅对话归档失败, 核心问答不受影响。

## 环境变量

所有配置通过 `FABRIC_` 前缀的 env 覆盖, 见 `app/config.py`:

```bash
FABRIC_REDIS_URL=redis://localhost:6379/0
FABRIC_MYSQL_HOST=localhost
FABRIC_MYSQL_PORT=3306
FABRIC_MYSQL_USER=root
FABRIC_MYSQL_PASSWORD=fabric123
FABRIC_MYSQL_DATABASE=fabric_rag
FABRIC_LLM_API_KEY=sk-...
FABRIC_LLM_BASE_URL=https://api.deepseek.com
```

## 测试

```bash
python tests/test_retrieval.py   # 检索指标
python tests/test_generation.py  # 生成质量
```
