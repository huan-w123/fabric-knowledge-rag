"""分环节评估 — 针对235条知识库"""
import sys, os, io, json, time, re, asyncio
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from openai import OpenAI
from app.config import settings
from app.router.intent import classify_intent
from app.chains.rag_chain import RAGChain
from app.chains.cost_chain import CostChain
from app.retrieval.hyde import HyDEEngine
from app.retrieval.reranker import Reranker
from app.retrieval.cache import CacheManager
from app.embedding.bge_m3 import BGEM3Embedding

client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)


def parse_json(text: str) -> dict:
    """鲁棒的JSON解析，处理markdown代码块包裹"""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # 尝试用正则提取JSON对象
        m = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except:
                pass
        return {"_parse_error": True, "_raw": text[:200]}


def llm_judge(prompt: str) -> str:
    r = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1, max_tokens=256,
    )
    return r.choices[0].message.content.strip()


# ============================================================
async def eval_one(q, embedder, reranker, hyde, cache, rag, cost):
    query = q["query"]
    cat = q.get("category", "")
    qid = q["id"]
    entry = {"id": qid, "query": query, "category": cat}
    t0 = time.time()

    # --- 节点1: 意图分类 ---
    try:
        pred = await classify_intent(query)
        j = llm_judge(
            f"评估意图分类是否准确。\n"
            f"用户问题: {query}\n"
            f"系统分类: {pred}\n"
            f"可选: fabric_knowledge(面料知识) / cost_estimate(成本估算) / general_chat(闲聊)\n"
            f'严格输出JSON,不要markdown包裹: {{"正确分类":"...","准确":true/false,"得分":1-5,"评语":"一句话"}}'
        )
        entry["intent"] = {"predicted": pred, "scores": parse_json(j)}
    except Exception as e:
        entry["intent"] = {"error": str(e), "scores": {"得分": 0}}

    # --- 节点2: HyDE改写 ---
    try:
        rewritten = await hyde.rewrite(query)
        j = llm_judge(
            f"评估查询改写的质量。\n"
            f"原问题: {query}\n"
            f"改写结果({len(rewritten)}条): {rewritten}\n"
            f"从覆盖度/准确性2个维度评1-5分。\n"
            f'严格输出JSON: {{"覆盖度":1-5,"准确性":1-5,"总分":1-5,"评语":"..."}}'
        )
        entry["hyde"] = {"n": len(rewritten), "queries": rewritten, "scores": parse_json(j)}
    except Exception as e:
        entry["hyde"] = {"error": str(e), "scores": {"总分": 0}}

    # --- 节点3: 检索+重排 ---
    try:
        docs = await rag.search_only(query, top_k=5)
        docs_text = "\n".join([
            f"[{i+1}] score={d['score']:.3f} | {d.get('metadata',{}).get('heading_path','')[:40]}\n"
            f"    {d['content'][:100]}"
            for i, d in enumerate(docs)
        ])
        j = llm_judge(
            f"评估检索结果与查询的相关性。\n"
            f"查询: {query}\n"
            f"检索结果:\n{docs_text}\n"
            f'严格输出JSON: {{"相关性":1-5,"多样性":1-5,"总分":1-5,"评语":"..."}}'
        )
        entry["retrieval"] = {"n": len(docs), "scores": parse_json(j)}
    except Exception as e:
        entry["retrieval"] = {"error": str(e), "scores": {"总分": 0}}

    # --- 节点4: LLM生成 ---
    try:
        answer = ""
        async for chunk in rag.generate(query, []):
            if chunk.get("event") == "token":
                answer += chunk["data"]
        context = "\n".join([d["content"][:200] for d in docs[:3]]) if docs else "无"
        j = llm_judge(
            f"评估RAG回答质量。\n"
            f"问题: {query}\n"
            f"知识库参考: {context[:500]}\n"
            f"系统回答: {answer[:1500]}\n"
            f"注意:如果知识库参考与问题无关,则只评估回答本身的准确性/相关性/完整性/专业性,不扣忠实度分。\n"
            f"评1-5:准确性(参数/事实是否正确)、相关性(是否切题)、完整性(是否覆盖要点)、专业性(术语/结构/逻辑)。\n"
            f'严格输出JSON: {{"准确性":X,"相关性":X,"完整性":X,"专业性":X,"总分":X,"评语":"..."}}'
        )
        entry["generation"] = {"len": len(answer), "scores": parse_json(j)}
    except Exception as e:
        entry["generation"] = {"error": str(e), "scores": {"总分": 0}}

    # --- 节点5: 成本估算(仅成本类) ---
    if cat == "成本估算":
        try:
            ans = ""
            async for chunk in cost.generate(query):
                if chunk.get("event") == "token":
                    ans += chunk["data"]
            j = llm_judge(
                f"评估成本估算回答。\n"
                f"问题: {query}\n"
                f"回答: {ans[:1500]}\n"
                f"评1-5:计算逻辑/数据合理性/完整性/专业性。\n"
                f'严格输出JSON: {{"计算逻辑":X,"数据合理性":X,"完整性":X,"专业性":X,"总分":X,"评语":"..."}}'
            )
            entry["cost"] = {"len": len(ans), "scores": parse_json(j)}
        except Exception as e:
            entry["cost"] = {"error": str(e), "scores": {"总分": 0}}

    entry["elapsed"] = round(time.time() - t0, 2)
    return entry


# ============================================================
async def main(skip: int = 0):
    with open("data/test_questions.json", "r", encoding="utf-8") as f:
        questions = json.load(f)

    total = len(questions)
    if skip >= total:
        print(f"skip={skip} >= 总数{total}, 无需续跑")
        return

    print(f"初始化组件 (向量库: {settings.vector_store_path})...")
    embedder = BGEM3Embedding()
    reranker = Reranker()
    hyde = HyDEEngine()
    cache = CacheManager()
    rag = RAGChain(embedder, reranker, hyde, cache)
    cost = CostChain()
    print(f"向量库记录数: {rag.store.count()}")
    print(f"续跑模式: 跳过前 {skip} 题, 从 {skip+1}/{total} 开始\n")

    results = [None] * skip  # 占位已跳过的题
    node_scores = {k: [] for k in ["intent", "hyde", "retrieval", "generation", "cost"]}

    for i, q in enumerate(questions):
        if i < skip:
            continue
        print(f"[{i+1:2d}/{total}] {q['query'][:55]}...", end=" ", flush=True)
        entry = await eval_one(q, embedder, reranker, hyde, cache, rag, cost)

        for node in ["intent", "hyde", "retrieval", "generation", "cost"]:
            nd = entry.get(node, {})
            sc = nd.get("scores", {})
            s = sc.get("总分", sc.get("得分", 0))
            if isinstance(s, (int, float)):
                node_scores[node].append(s)

        # 各节点输出汇总
        el = entry["elapsed"]
        intent_pred = entry.get("intent", {}).get("predicted", "?")
        intent_sc = entry.get("intent", {}).get("scores", {}).get("得分", "?")
        hyde_n = entry.get("hyde", {}).get("n", 0)
        hyde_sc = entry.get("hyde", {}).get("scores", {}).get("总分", "?")
        ret_n = entry.get("retrieval", {}).get("n", 0)
        ret_sc = entry.get("retrieval", {}).get("scores", {}).get("总分", "?")
        gen_len = entry.get("generation", {}).get("len", 0)
        gen_sc = entry.get("generation", {}).get("scores", {}).get("总分", "?")
        gen_preview = entry.get("generation", {}).get("scores", {}).get("评语", "")[:40]

        # 节点1: 意图
        print(f"\n  ├─ 意图: {intent_pred} (得分={intent_sc})", end="")
        # 节点2: HyDE
        print(f"\n  ├─ 改写: {hyde_n}条子查询 (得分={hyde_sc})", end="")
        # 节点3: 检索 (Top1)
        ret_docs = entry.get("retrieval", {}).get("scores", {})
        ret_detail = entry.get("retrieval", {}).get("scores", {}).get("评语", "")[:50]
        print(f"\n  ├─ 检索: {ret_n}条命中 (得分={ret_sc}) {ret_detail}", end="")
        # 节点4: 生成
        gen_ans = entry.get("generation", {}).get("scores", {})
        print(f"\n  ├─ 生成: {gen_len}字 (得分={gen_sc}) {gen_preview}", end="")
        # 节点5: 成本
        if "cost" in entry:
            cost_sc = entry.get("cost", {}).get("scores", {}).get("总分", "?")
            cost_len = entry.get("cost", {}).get("len", 0)
            print(f"\n  └─ 成本: {cost_len}字 (得分={cost_sc})", end="")
        else:
            print(f"\n  └─ 成本: 跳过", end="")
        print(f"\n  ⏱ {el}s", flush=True)

        results.append(entry)

    # ============================================================
    # 报告
    # ============================================================
    print(f"\n{'='*65}")
    print(f"分环节评估报告 (基于 {rag.store.count()} 条向量数据)")
    if skip > 0:
        print(f"(续跑: 前 {skip} 题数据来自之前运行)")
    print(f"{'='*65}")

    node_names = {"intent": "意图分类", "hyde": "HyDE改写", "retrieval": "检索+重排",
                  "generation": "LLM生成", "cost": "成本估算"}
    weights = {"intent": 0.10, "hyde": 0.15, "retrieval": 0.20, "generation": 0.40, "cost": 0.15}
    weighted = 0

    for node, name in node_names.items():
        scores = node_scores[node]
        if scores:
            avg = sum(scores) / len(scores)
            print(f"  {name:12s}: avg={avg:.2f}  min={min(scores):.0f}  max={max(scores):.0f}  "
                  f"n={len(scores)}  (权重{weights[node]*100:.0f}%)")
            weighted += avg * weights[node]
        else:
            print(f"  {name:12s}: (无数据)")
    print(f"  {'─' * 50}")
    print(f"  {'加权总分':12s}: {weighted:.2f} / 5.0")

    # 分类别统计
    cat_scores = {}
    for r in results:
        if r is None:
            continue
        cat = r["category"]
        gs = r.get("generation", {}).get("scores", {}).get("总分", 0)
        if isinstance(gs, str):  # 解析失败的字符串
            gs = 0
        if cat not in cat_scores:
            cat_scores[cat] = []
        cat_scores[cat].append(float(gs) if gs else 0)
    print(f"\n按问题类别:")
    for cat, scores in sorted(cat_scores.items(), key=lambda x: -sum(x[1])/len(x[1])):
        avg = sum(scores) / len(scores)
        print(f"  {cat:15s}: avg_gen={avg:.2f} (n={len(scores)})")

    # 保存
    valid_results = [r for r in results if r is not None]
    output = {
        "config": {"vector_store_count": rag.store.count(), "test_questions": len(questions), "skip": skip},
        "summary": {
            node: {"avg": round(sum(s) / len(s), 2) if s else 0, "count": len(s)}
            for node, s in node_scores.items()
        },
        "weighted_total": round(weighted, 2),
        "by_category": {cat: {"avg": round(sum(s) / len(s), 2)} for cat, s in cat_scores.items()},
        "details": valid_results,
    }
    with open("data/eval_final.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: data/eval_final.json")


if __name__ == "__main__":
    skip = 0
    args = sys.argv[1:]
    for a in args:
        if a.startswith("--resume="):
            skip = int(a.split("=")[1])
        elif a == "--resume":
            skip = int(args[args.index("--resume") + 1]) if len(args) > args.index("--resume") + 1 else 0
    asyncio.run(main(skip=skip))
