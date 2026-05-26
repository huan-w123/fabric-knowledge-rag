import re
from app.llm_client import get_client
from app.config import settings

INTENT_LABELS = ["fabric_knowledge", "cost_estimate", "general_chat", "supplier"]

# 规则快速路径: 避免不必要的 LLM 调用
_SUPPLIER_PATTERNS = [
    re.compile(r"(供应商|供货商|厂家|批发商|货源|进货|拿货|采购渠道)"),
    re.compile(r"(怎么联系|联系方式|电话|微信|客服)"),
    re.compile(r"(有没有|哪里有|哪里买|推荐).{0,6}(供应商|厂家|商家|店铺)"),
]
_COST_PATTERNS = [
    re.compile(r"(多少钱|价格|成本|费用|报价|预算|划算|便宜|贵)"),
    re.compile(r"(估算|核算|计算).{0,4}(成本|费用|价格)"),
    re.compile(r"(做|定制|生产|采购)\d{1,6}(件|条|个|米|码)"),
]
_CHAT_PATTERNS = [
    re.compile(r"^(你好|您好|嗨|哈喽|hello|hi)\b"),
    re.compile(r"^(谢谢|感谢|再见|拜拜|bye)\b"),
    re.compile(r"^(你是谁|你能做什么|介绍一下|你叫什么)"),
]
INTENT_PROMPT = """判断意图，只返回一个标签:
- fabric_knowledge: 面料知识/规格/工艺/选购
- cost_estimate: 成本/价格/用量计算
- general_chat: 闲聊/打招呼/非专业

用户问题：{query}
标签："""


async def classify_intent(query: str) -> str:
    # 规则快速判断 (省 1-3s LLM 调用)
    for pat in _SUPPLIER_PATTERNS:
        if pat.search(query):
            return "supplier"
    for pat in _COST_PATTERNS:
        if pat.search(query):
            return "cost_estimate"
    for pat in _CHAT_PATTERNS:
        if pat.search(query):
            return "general_chat"

    # 面料相关的明确关键词 → 直接判为 fabric_knowledge
    fabric_keywords = [
        "面料", "棉", "涤纶", "尼龙", "锦纶", "氨纶", "真丝", "羊毛", "麻", "混纺",
        "克重", "幅宽", "门幅", "纱支", "支数", "密度", "缩水", "色牢度",
        "透气", "抗菌", "防紫外线", "防泼水", "阻燃", "防静电", "吸湿排汗",
        "工艺", "染色", "印花", "后整理", "织造", "纺纱",
        "GB/T", "FZ/T", "ISO", "标准", "检测", "测试",
        "天丝", "莫代尔", "莱赛尔", "竹纤维", "灯芯绒", "牛仔", "雪纺",
        "T恤", "衬衫", "西装", "裙子", "羽绒服", "冲锋衣",
    ]
    if any(kw in query for kw in fabric_keywords):
        return "fabric_knowledge"

    # 兜底: LLM 分类
    client = get_client()
    try:
        resp = await client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": "只返回一个分类标签。"},
                {"role": "user", "content": INTENT_PROMPT.format(query=query)},
            ],
            temperature=0.1,
            max_tokens=16,
        )
        label = resp.choices[0].message.content.strip().lower()
        for valid in INTENT_LABELS:
            if valid in label:
                return valid
    except Exception:
        pass
    return "fabric_knowledge"
