from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # DeepSeek LLM
    llm_api_key: str = "sk-b7676ce7e8a249799835ddd41a0654aa"
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.7

    # DashScope Embedding (本地BGE-M3替代后不再使用)
    embedding_api_key: str = ""
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_model: str = "BAAI/bge-large-zh-v1.5"
    embedding_dim: int = 1024

    # Rerank (使用LLM进行重排)
    rerank_model: str = "deepseek-chat"

    # 向量存储 (本地FAISS)
    vector_store_path: str = "data/vector_store"

    # Retrieval
    top_k_retrieval: int = 50
    top_k_rerank: int = 5
    dense_weight: float = 0.7  # 稠密检索权重(主导),稀疏为补充
    sparse_weight: float = 0.3  # BGE-M3学习到的稀疏词权重,作为稠密的补充

    # Chunking
    parent_chunk_size: int = 512
    parent_chunk_overlap: int = 64
    child_chunk_size: int = 64
    child_chunk_overlap: int = 16

    # 缓存
    cache_ttl: int = 3600  # 1 hour
    cache_max_size: int = 1000

    # Redis (hot layer conversation storage)
    redis_url: str = "redis://localhost:6379/0"
    redis_max_rounds: int = 20
    redis_similarity_threshold: float = 1.0  # BM25最低分数(可调)
    redis_similarity_top_k: int = 3

    # MySQL (cold layer archive)
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = ""
    mysql_database: str = "fabric_rag"
    mysql_pool_size: int = 4

    # Paths
    raw_data_dir: str = "data/raw"

    model_config = {"env_prefix": "FABRIC_", "env_file": ".env", "extra": "ignore"}


settings = Settings()
