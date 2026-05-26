from app.llm_client import get_client
from app.config import settings
from app.chains.prompts import COST_ESTIMATE_PROMPT


class CostChain:
    async def generate(self, query: str):
        client = get_client()
        prompt = COST_ESTIMATE_PROMPT.format(
            context="使用通用面料成本数据。",
            query=query,
        )
        yield {"event": "status", "data": "正在计算成本..."}

        stream = await client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": "你是一个专业的面料成本核算师。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                yield {"event": "token", "data": delta.content}
        yield {"event": "done", "data": ""}
