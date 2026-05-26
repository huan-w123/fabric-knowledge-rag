from pydantic import BaseModel, Field
from typing import Optional, Literal


class ChatRequest(BaseModel):
    query: str = Field(..., description="用户问题")
    history: list[dict] = Field(default_factory=list, description="对话历史")
    stream: bool = Field(default=True, description="是否流式输出")
    user_id: str = Field(default="anonymous", description="用户标识")
    session_id: str | None = Field(default=None, description="会话标识(不传则自动生成)")


class SearchRequest(BaseModel):
    query: str = Field(..., description="检索查询")
    top_k: int = Field(default=10, ge=1, le=50)
    # 元数据过滤
    category: Optional[str] = Field(default=None, description="品类过滤(棉织物/涤纶/锦纶/混纺/功能性等)")
    season: Optional[str] = Field(default=None, description="季节过滤(春夏/秋冬/四季)")
    supplier: Optional[str] = Field(default=None, description="供应商过滤")
    price_min: Optional[float] = Field(default=None, description="最低单价(元/米)")
    price_max: Optional[float] = Field(default=None, description="最高单价(元/米)")
    weight_min: Optional[float] = Field(default=None, description="最低克重(g/m²)")
    weight_max: Optional[float] = Field(default=None, description="最高克重(g/m²)")
    features: Optional[list[str]] = Field(default=None, description="特性过滤(透气/抗菌/防紫外线等)")
    source: Optional[str] = Field(default=None, description="数据来源过滤(erp_materials/knowledge_base)")
    # 兼容旧参数
    fabric_type: Optional[str] = Field(default=None, description="[已废弃] 请用 category")
    weight_range: Optional[tuple[float, float]] = Field(default=None, description="[已废弃] 请用 weight_min/weight_max")


class EvaluateRequest(BaseModel):
    query: str = Field(..., description="成本估算查询")
    stream: bool = Field(default=True, description="是否流式输出")


class SourceDocument(BaseModel):
    content: str
    metadata: dict
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceDocument] = Field(default_factory=list)
    intent: Optional[str] = None


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
