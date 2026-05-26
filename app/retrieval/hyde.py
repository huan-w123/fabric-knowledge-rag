import re
from app.llm_client import get_client
from app.config import settings


# ── 明确/模糊判断 ──
_SKIP_REWRITE_PATTERNS = [
    re.compile(p) for p in [
        r"GB/T\s*\d", r"ISO\s*\d", r"[A-Z]{2,}\d+",
        r"\d+[支丹尼尔Dd]",
        r"(多少钱|价格|成本|费用|报价)",
        r"(供应商|厂家|品牌|哪里买)",
        r"(克重|密度|幅宽|厚度)",
        r"(透气|抗菌|防紫外线|防泼水|阻燃|防静电|吸湿排汗)",
    ]
]
_FORCE_REWRITE_PATTERNS = [
    re.compile(p) for p in [
        r"^(怎么样|好不好|哪种|哪个|什么)",
        r"(是什么|什么是|为什么)",
        r"(区别|差异|不同|比较)",
    ]
]

# ── 复杂问题信号 ──
_COMPLEX_PATTERNS = [
    re.compile(p) for p in [
        r"(分别|各自|各).{0,5}(适合|适用|用于|选|推荐)",    # "分别适合什么"
        r"(以及|还有|另外|同时|并且|而且).{0,20}(适合|适用|怎么|如何|选|区别|不同)", # "以及怎么选"
        r"(对比|比较|vs|VS).{0,10}(以及|和|还有)",          # "对比...以及..."
        r"(首先|然后|接着|最后).{2,}",                      # 步骤性
        r"(一方面|另一方面|另外|此外)",                      # 多角度
        r"^.{20,}(以及|并且|而且|同时.{0,10}(还要|另外)).{5,}", # 长问题含并列
        r"(多少钱|价格).{0,20}(以及|还有|和).{0,20}(区别|不同|是什么)", # 价格+对比
    ]
]


def should_rewrite(query: str) -> bool:
    for pat in _SKIP_REWRITE_PATTERNS:
        if pat.search(query):
            return False
    if len(query.strip()) < 10:
        return True
    for pat in _FORCE_REWRITE_PATTERNS:
        if pat.search(query):
            return True
    if len(query.strip()) >= 30:
        return False
    return True


def is_complex(query: str) -> bool:
    """判断是否需要拆解为原子子问题 (多条件、多场景、步骤性)"""
    for pat in _COMPLEX_PATTERNS:
        if pat.search(query):
            return True
    # 含多个问号通常是多问题
    if query.count("?") + query.count("？") >= 2:
        return True
    return False


# ── Prompts ──

COMPLEX_DECOMPOSE_PROMPT = """你是服装面料专家。将用户的复杂问题拆解为2-4个独立的原子子问题。

规则:
- 每个子问题是一个完整的、可独立检索的面料知识查询
- 子问题之间不应有重叠
- 保持原问题的专业术语和上下文
- 每行一个子问题

用户问题: {query}
子问题:"""


KEYWORD_PROMPT = """你是服装面料检索专家。将用户问题拆解为适合面料知识库检索的关键词短语。

要求:
- 每行一个具体的面料品类名、标准号、工艺名、参数名或核心概念
- 关键词必须能在面料知识库或ERP物料数据中检索到
- 从不同维度拆解: 面料品类、测试标准、规格参数、工艺方法、性能指标
- 最多4条，每条5-15字

用户问题: {query}
关键词:"""


class HyDEEngine:
    """查询改写引擎: 复杂问题拆解 + 关键词分解"""

    async def _llm(self, system_prompt: str, query: str, max_tokens: int = 200) -> str:
        client = get_client()
        resp = await client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ],
            temperature=0.1,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""

    async def decompose_complex(self, query: str) -> list[str]:
        """拆解复杂问题为原子子问题"""
        text = await self._llm(COMPLEX_DECOMPOSE_PROMPT, query)
        subs = [line.strip() for line in text.strip().split("\n") if line.strip()]
        # 去掉编号前缀 "1. " "2、"
        cleaned = [re.sub(r"^\d+[\.\、\)\s]+", "", s) for s in subs]
        return cleaned[:4]

    async def decompose_keywords(self, query: str) -> list[str]:
        """拆解为检索关键词"""
        text = await self._llm(KEYWORD_PROMPT, query)
        return [line.strip() for line in text.strip().split("\n") if line.strip()][:4]

    async def rewrite(self, query: str) -> list[str]:
        """根据问题复杂度选择拆解策略"""
        if is_complex(query):
            # 复杂问题: 拆原子子问题 + 关键词
            subs = await self.decompose_complex(query)
            keywords = await self.decompose_keywords(query)
            all_queries = [query] + subs + keywords
        else:
            keywords = await self.decompose_keywords(query)
            all_queries = [query] + keywords

        # 去重
        seen = set()
        unique = []
        for q in all_queries:
            q_norm = "".join(q.split()).lower()
            if q_norm not in seen and len(q.strip()) >= 2:
                seen.add(q_norm)
                unique.append(q)
        return unique[:6]
