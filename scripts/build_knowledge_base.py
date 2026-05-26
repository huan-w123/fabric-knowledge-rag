"""
知识库构建流水线：
1. MD文件 → 按章节分块 (300-800字/块)
2. JSON条目 → 按title+content整理
3. 清洗 → 去除无效字符、Markdown残留
4. 预览清洗效果
5. 向量化入库
"""
import sys, os, io, json, re, asyncio
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from pathlib import Path
from app.embedding.bge_m3 import BGEM3Embedding
from app.retrieval.local_store import LocalVectorStore

KB_DIR = Path("data/knowledge_base")
TARGET_MIN = 100   # 最小chunk字数（低于则合并）
TARGET_MAX = 800   # 目标最大chunk字数


# ============================================================
# 1. MD章节分块器
# ============================================================
def chunk_md_by_section(text: str, source: str) -> list[dict]:
    """按 # / ## / ### 标题拆分MD文档，保留层次结构"""
    lines = text.split("\n")
    chunks = []
    current_title = ""
    current_section = ""
    current_heading = ""
    heading_stack = []  # [(level, heading), ...]

    for line in lines:
        # 检测标题行
        m = re.match(r"^(#{1,4})\s+(.+)$", line)
        if m:
            level = len(m.group(1))
            heading = m.group(2).strip()

            # 保存上一个section
            if current_section.strip() and len(current_section) >= TARGET_MIN:
                chunks.append({
                    "content": current_section.strip(),
                    "metadata": {
                        "source": source,
                        "title": current_title,
                        "heading": current_heading,
                        "heading_path": " > ".join([h for _, h in heading_stack] + [heading]),
                        "chunk_type": "knowledge_base",
                    }
                })

            # 更新层级
            if level == 1:
                current_title = heading
                heading_stack = [(1, heading)]
            elif level == 2:
                heading_stack = [h for h in heading_stack if h[0] < 2] + [(2, heading)]
            elif level >= 3:
                heading_stack = [h for h in heading_stack if h[0] < 3] + [(3, heading)]

            current_heading = heading
            current_section = line + "\n" if level >= 3 else ""

        else:
            current_section += line + "\n"

    # 最后一个section
    if current_section.strip() and len(current_section) >= TARGET_MIN:
        chunks.append({
            "content": current_section.strip(),
            "metadata": {
                "source": source,
                "title": current_title,
                "heading": current_heading,
                "heading_path": " > ".join([h for _, h in heading_stack]),
                "chunk_type": "knowledge_base",
            }
        })

    # 合并过短的chunks
    merged = []
    buffer = ""
    buffer_meta = None
    for c in chunks:
        content = c["content"]
        if buffer and len(buffer) + len(content) <= TARGET_MAX:
            buffer += "\n\n" + content
        elif buffer:
            merged.append({"content": buffer, "metadata": buffer_meta})
            buffer = content
            buffer_meta = c["metadata"]
        else:
            buffer = content
            buffer_meta = c["metadata"]

    if buffer:
        merged.append({"content": buffer, "metadata": buffer_meta})

    return merged


# ============================================================
# 2. 清洗器
# ============================================================
def clean_chunk(text: str) -> str:
    """清除Markdown残留和无效字符"""
    # 去除分隔线
    text = re.sub(r"^---+$", "", text, flags=re.MULTILINE)
    # 粗体标记转为普通文字
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    # 斜体标记
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"_(.+?)_", r"\1", text)
    # 行内代码标记
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # 图片链接 (仅保留alt text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    # 普通链接
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # 连续空行压缩为单个空行
    text = re.sub(r"\n{3,}", "\n\n", text)
    # 首尾空白
    text = text.strip()
    return text


def show_cleaning_preview(chunks: list[dict], n: int = 5):
    """展示清洗前后对比"""
    print(f"\n{'='*60}")
    print(f"清洗效果预览 (共{len(chunks)}块, 展示前{n}块)")
    print(f"{'='*60}")

    for i, c in enumerate(chunks[:n]):
        raw = c["content"]
        cleaned = clean_chunk(raw)

        # 统计差异
        raw_chars = len(raw)
        clean_chars = len(cleaned)
        removed = raw_chars - clean_chars

        print(f"\n--- 块 [{i+1}] source={c['metadata'].get('source','')[:30]} "
              f"heading={c['metadata'].get('heading','')[:30]} ---")
        print(f"原始: {raw_chars}字 | 清洗后: {clean_chars}字 | 去除: {removed}字")
        if removed > 0:
            # 展示被去除的字符
            diff_examples = []
            if re.findall(r"\*\*(.+?)\*\*", raw):
                diff_examples.append("粗体标记**")
            if re.findall(r"\[.+\]\(.+\)", raw):
                diff_examples.append("链接")
            if re.findall(r"^---+$", raw, re.MULTILINE):
                diff_examples.append("分隔线---")
            if diff_examples:
                print(f"去除内容: {', '.join(diff_examples)}")

        # 展示前80字
        preview = cleaned[:120].replace("\n", "\\n")
        print(f"预览: {preview}...")


# ============================================================
# 3. 处理所有文件
# ============================================================
def load_all_files() -> list[dict]:
    all_chunks = []

    # --- MD文件 ---
    md_files = sorted(KB_DIR.glob("*.md"))
    print(f"找到 {len(md_files)} 个MD文件")

    for fp in md_files:
        with open(fp, "r", encoding="utf-8") as f:
            text = f.read()
        source = fp.stem
        chunks = chunk_md_by_section(text, source)
        print(f"  {fp.name}: {len(chunks)} 块")
        all_chunks.extend(chunks)

    # --- JSON文件 ---
    json_files = sorted(KB_DIR.glob("*.json"))
    print(f"\n找到 {len(json_files)} 个JSON文件")

    for fp in json_files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            for item in data:
                title = item.get("title", "")
                content = item.get("content", "")
                keywords = item.get("keywords", [])
                category = item.get("category", "")
                subcategory = item.get("subcategory", "")

                all_chunks.append({
                    "content": f"## {title}\n\n{content}",
                    "metadata": {
                        "source": f"{fp.stem}#{item.get('id','')}",
                        "title": title,
                        "heading": title,
                        "heading_path": f"{category} > {subcategory} > {title}" if subcategory else title,
                        "category": category,
                        "subcategory": subcategory,
                        "keywords": keywords,
                        "chunk_type": "knowledge_base_json",
                    }
                })
            print(f"  {fp.name}: {len(data)} 条")
        elif isinstance(data, dict):
            # Handle dict format
            count = 0
            for k, v in data.items():
                if isinstance(v, str) and len(v) > 50:
                    all_chunks.append({
                        "content": v,
                        "metadata": {"source": f"{fp.stem}#{k}", "title": k, "heading": k,
                                     "chunk_type": "knowledge_base_json"}
                    })
                    count += 1
            print(f"  {fp.name}: {count} 条")

    return all_chunks


# ============================================================
# 4. 主流程
# ============================================================
async def main():
    # 阶段1: 加载分块
    print("=" * 60)
    print("阶段1: 加载并分块")
    print("=" * 60)
    raw_chunks = load_all_files()
    print(f"\n总计: {len(raw_chunks)} 个原始块")

    # 阶段2: 清洗预览
    print("\n" + "=" * 60)
    print("阶段2: 清洗预览")
    print("=" * 60)
    show_cleaning_preview(raw_chunks, n=6)

    # 阶段3: 清洗全部 + 统计
    print(f"\n{'='*60}")
    print("阶段3: 清洗全部数据")
    print(f"{'='*60}")
    cleaned_chunks = []
    for c in raw_chunks:
        cleaned = clean_chunk(c["content"])
        if len(cleaned) >= 30:
            cleaned_chunks.append({"content": cleaned, "metadata": c["metadata"]})

    total_chars = sum(len(c["content"]) for c in cleaned_chunks)
    avg_chars = total_chars / len(cleaned_chunks) if cleaned_chunks else 0
    print(f"清洗后: {len(cleaned_chunks)} 块 (过滤{len(raw_chunks)-len(cleaned_chunks)}块)")
    print(f"总字数: {total_chars} | 平均: {avg_chars:.0f} 字/块")
    size_dist = {"<100": 0, "100-300": 0, "300-500": 0, "500-800": 0, "800+": 0}
    for c in cleaned_chunks:
        l = len(c["content"])
        if l < 100: size_dist["<100"] += 1
        elif l < 300: size_dist["100-300"] += 1
        elif l < 500: size_dist["300-500"] += 1
        elif l < 800: size_dist["500-800"] += 1
        else: size_dist["800+"] += 1
    print(f"分布: {size_dist}")

    # 阶段3.5: 加载ERP物料数据
    print(f"\n{'='*60}")
    print("阶段3.5: 加载ERP物料数据")
    print(f"{'='*60}")
    erp_path = Path("data/erp_materials.json")
    erp_chunks = []
    if erp_path.exists():
        with open(erp_path, "r", encoding="utf-8") as f:
            erp_items = json.load(f)
        for item in erp_items:
            content_parts = [f"{item.get('fabric_name','')} ({item.get('material_code','')})"]
            if item.get("composition"):
                content_parts.append(f"成分: {item['composition']}")
            if item.get("specs"):
                content_parts.append(f"规格: {item['specs']}")
            features = item.get("features", [])
            if features:
                content_parts.append(f"特性: {', '.join(features)}")
            meta = {
                "source": "erp_materials",
                "material_code": item.get("material_code", ""),
                "category": item.get("category", ""),
                "supplier": item.get("supplier", ""),
                "price_per_meter": item.get("price_per_meter"),
                "weight_gm2": item.get("weight_gm2"),
                "season": item.get("season", ""),
                "features": features,
                "moq": item.get("moq"),
                "lead_time": item.get("lead_time"),
            }
            erp_chunks.append({"content": " | ".join(content_parts), "metadata": meta})
        print(f"加载 {len(erp_chunks)} 条ERP物料数据")
    else:
        print("未找到ERP物料数据文件")
    cleaned_chunks.extend(erp_chunks)

    # 阶段4: 向量化入库 (所有数据就绪后才动磁盘)
    print(f"\n{'='*60}")
    print("阶段4: 向量化入库")
    print(f"{'='*60}")
    embedder = BGEM3Embedding()
    store = LocalVectorStore(embedder)
    old_count = store.count()
    print(f"当前向量库: {old_count} 条记录")
    # 只有全部块准备完毕后, 才清空旧库
    if old_count > 0:
        store.clear()
        print("旧库已清空, 开始入库...")

    batch_size = 5
    for i in range(0, len(cleaned_chunks), batch_size):
        batch = cleaned_chunks[i:i + batch_size]
        await store.add_documents(batch)
        pct = min(i + batch_size, len(cleaned_chunks)) / len(cleaned_chunks) * 100
        print(f"  入库 [{min(i+batch_size, len(cleaned_chunks))}/{len(cleaned_chunks)}] ({pct:.0f}%)"
              , end="\r")
    print(f"\n入库完成！当前向量库: {store.count()} 条记录")

    # 阶段5: 检索验证
    print(f"\n{'='*60}")
    print("阶段5: 检索验证")
    print(f"{'='*60}")
    test_queries = [
        "纯棉面料的特点和克重",
        "涤纶和锦纶有什么区别",
        "夏季服装用什么面料好",
        "面料成本怎么核算",
        "纺织品色牢度标准是多少",
    ]
    for q in test_queries:
        results = await store.hybrid_search(q, top_k=3)
        print(f"\n查询: {q}")
        for i, (content, meta, score) in enumerate(results):
            header = meta.get("heading_path", meta.get("heading", ""))[:50]
            preview = content[:80].replace("\n", " ")
            print(f"  [{i+1}] score={score:.3f} | {header}")
            print(f"       {preview}...")

    print(f"\n{'='*60}")
    print("完成！")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
