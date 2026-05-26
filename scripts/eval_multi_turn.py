"""多轮对话评估 — 50组 × 2-4轮，测试上下文理解和回答质量"""
import sys, os, json, time, re, asyncio
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding='utf-8')

from openai import OpenAI
from app.config import settings

client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
BACKEND = "http://localhost:8001"


def parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"): text = re.sub(r"^```\w*\n?", "", text); text = re.sub(r"\n?```$", "", text)
    try: return json.loads(text)
    except:
        m = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if m:
            try: return json.loads(m.group())
            except: pass
        return {"_raw": text[:100]}


def judge(prompt: str) -> dict:
    r = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1, max_tokens=256,
    )
    return parse_json(r.choices[0].message.content.strip())


async def test_one_group(group: dict) -> dict:
    """测试一组多轮对话，返回每轮评分"""
    gid = group["id"]
    topic = group["topic"]
    turns = group["turns"]
    results = []
    history = []

    for ti, query in enumerate(turns):
        try:
            import requests
            resp = requests.post(f"{BACKEND}/chat", json={
                "query": query, "history": history,
                "user_id": "eval", "session_id": f"multi-{gid}"
            }, stream=True, timeout=60)

            tokens = []; event = None
            for line in resp.iter_lines(decode_unicode=True):
                if not line: continue
                if line.startswith("event:"): event = line[6:].strip()
                elif line.startswith("data:") and event == "token": tokens.append(line[5:].strip())

            answer = '\n'.join(tokens)

            # 评分维度
            prompt = f"""评估这轮多轮对话的回答质量。这是第{ti+1}轮/{len(turns)}轮。
对话历史: {json.dumps(history[-4:], ensure_ascii=False)}
本轮问题: {query}
模型回答: {answer[:800]}

从以下维度评1-5分:
- 上下文理解: 是否基于历史对话理解当前问题
- 准确性: 回答的事实和数据是否正确
- 相关性: 是否切题回答
- 完整性: 是否覆盖了问题要点
- 格式清晰: 是否层次分明易读

严格输出JSON: {{"上下文理解":X,"准确性":X,"相关性":X,"完整性":X,"格式清晰":X,"总分":X,"评语":"一句话"}}"""

            scores = judge(prompt)
            total = scores.get("总分", sum(
                scores.get(k, 0) for k in ["上下文理解","准确性","相关性","完整性","格式清晰"]) / 5)

            results.append({
                "turn": ti + 1, "query": query,
                "answer_len": len(answer), "scores": scores,
                "computed_total": round(total, 1)
            })

            # 更新历史
            history.append({"role": "user", "content": query})
            history.append({"role": "assistant", "content": answer[:500]})

        except Exception as e:
            results.append({"turn": ti + 1, "query": query, "error": str(e), "scores": {"总分": 0}})

    return {"id": gid, "topic": topic, "turns": len(turns), "results": results}


async def main():
    with open("data/multi_turn_test.json", "r", encoding="utf-8") as f:
        groups = json.load(f)

    print(f"多轮对话评估 — {len(groups)}组测试")
    print(f"LLM: {settings.llm_model} @ {settings.llm_base_url}")
    print("=" * 65)

    all_scores = {"上下文理解": [], "准确性": [], "相关性": [], "完整性": [], "格式清晰": []}
    total_turns = 0

    for gi, g in enumerate(groups):
        print(f"\n[{gi+1:2d}/{len(groups)}] {g['topic']}: {' → '.join(g['turns'][:3])}")
        entry = await test_one_group(g)

        group_totals = []
        for r in entry["results"]:
            sc = r.get("scores", {})
            s = sc.get("总分", sc.get("computed_total", 0))
            if isinstance(s, (int, float)) and s > 0:
                group_totals.append(s)
                for k in all_scores:
                    if k in sc: all_scores[k].append(sc[k])
            err = r.get("error", "")
            tag = f"  T{r['turn']}: {s:.1f}" if not err else f"  T{r['turn']}: ERR"
            comment = sc.get("评语", "")[:50]
            print(f"{tag} | {comment}")
            total_turns += 1

    # 报告
    print(f"\n{'='*65}")
    print(f"多轮对话评估报告 ({total_turns}轮)")
    print(f"{'='*65}")
    for k, v in all_scores.items():
        if v:
            print(f"  {k:8s}: avg={sum(v)/len(v):.2f}  min={min(v):.0f}  max={max(v):.0f}  n={len(v)}")

    overall = []
    for k, v in all_scores.items():
        if v: overall.extend(v)
    if overall:
        print(f"  {'─'*45}")
        print(f"  {'综合':8s}: avg={sum(overall)/len(overall):.2f} / 5.0")

    # 保存
    out_path = "data/eval_multi_turn.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"scores": all_scores, "avg_overall": sum(overall)/len(overall) if overall else 0}, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
