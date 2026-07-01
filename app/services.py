from __future__ import annotations

import html
import json
import math
import os
from uuid import uuid4

from dotenv import load_dotenv
from zhipuai import ZhipuAI

from .parsers import parse_relations
from .retrieval import (
    DEFAULT_DB_PATH,
    PROJECT_ROOT,
    db_path_for_document,
    load_or_create_vectorstore,
    retrieve_contexts,
)
from .schemas import CharacterRelation, RelationGraphResponse

load_dotenv(PROJECT_ROOT / ".env")

STATIC_DIR = PROJECT_ROOT / "static"
BATCH_CONTEXT_SIZE = 8


def get_api_key() -> str:
    api_key = os.getenv("ZHIPU_API_KEY")
    if not api_key:
        raise RuntimeError("Please set ZHIPU_API_KEY in .env file.")
    return api_key


def build_relation_prompt(context: str, question: str, *, batch_label: str = "") -> str:
    return f"""
你是严谨的中文小说人物关系分析助手。
你会收到一批由检索系统召回的原文片段{batch_label}。请只依据这些片段，总结与用户问题相关的人物关系。
如果片段没有直接写明关系，可以根据同一片段中的行为、称谓、事件和互动做谨慎推断，但必须在 evidence 中说明依据；不能编造片段外事实。
尽量抽取完整，不要只关注主角；亲属、婚恋、敌对、同盟、雇佣、师徒、上下级、朋友、战友、利益冲突、照顾关系都要保留。
同一批内同一对人物可合并为一条关系。人物名称使用原文中最常见的称呼。

只返回严格 JSON，不要使用 Markdown。
JSON schema:
{{
  "answer": "用中文概括本批片段中发现的人物关系",
  "relations": [
    {{"source": "人物A", "target": "人物B", "relation": "简短中文关系标签", "evidence": "证据或推断依据"}}
  ]
}}

召回的原文片段:
{context}

用户问题:
{question}
""".strip()


def build_merge_prompt(
    *,
    question: str,
    batch_answers: list[str],
    relations: list[CharacterRelation],
) -> str:
    relation_items = [
        {"source": r.source, "target": r.target, "relation": r.relation, "evidence": r.evidence}
        for r in relations
    ]
    return f"""
你是中文小说人物关系图谱整理助手。
下面是多个批次从召回片段中抽取出来的人物关系候选。请在所有批次结束后统一合并、去重、纠错，并输出最终关系图数据。

要求：
1. 合并同一对人物的重复关系，保留信息量最高的关系标签和证据。
2. 如果 A-B 与 B-A 表达的是同一关系，合并为一条；方向只在上下级、父母子女、雇佣等有方向意义时保留。
3. 不要删除重要支线人物关系；最终尽量完整，但排除明显重复、空泛或证据不足的关系。
4. answer 要总结最终人物关系网络，而不是只复述批次结果。
5. 只返回严格 JSON，不要使用 Markdown。

JSON schema:
{{
  "answer": "用中文总结最终人物关系网络",
  "relations": [
    {{"source": "人物A", "target": "人物B", "relation": "简短中文关系标签", "evidence": "综合后的证据"}}
  ]
}}

用户问题:
{question}

各批次摘要:
{chr(10).join(f"- {answer}" for answer in batch_answers if answer)}

候选关系 JSON:
{json.dumps(relation_items, ensure_ascii=False)}
""".strip()


def call_glm_with_prompt(api_key: str, prompt: str) -> tuple[str, list[CharacterRelation]]:
    client = ZhipuAI(api_key=api_key)
    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return parse_relations(response.choices[0].message.content)


def call_glm_for_relations(
    api_key: str,
    context: str,
    question: str,
    *,
    batch_label: str = "",
) -> tuple[str, list[CharacterRelation]]:
    return call_glm_with_prompt(api_key, build_relation_prompt(context, question, batch_label=batch_label))


def merge_relations_locally(relations: list[CharacterRelation]) -> list[CharacterRelation]:
    merged: dict[tuple[str, str, str], CharacterRelation] = {}
    for rel in relations:
        source = rel.source.strip()
        target = rel.target.strip()
        label = rel.relation.strip()
        if not source or not target or not label or source == target:
            continue

        pair = tuple(sorted((source, target)))
        key = (pair[0], pair[1], label)
        existing = merged.get(key)
        if existing is None:
            merged[key] = CharacterRelation(
                source=source,
                target=target,
                relation=label,
                evidence=rel.evidence.strip(),
            )
            continue
        if rel.evidence and rel.evidence not in existing.evidence:
            existing.evidence = "；".join(part for part in (existing.evidence, rel.evidence) if part)
    return list(merged.values())


def summarize_relations_in_batches(
    *,
    api_key: str,
    contexts: list[str],
    question: str,
    batch_size: int = BATCH_CONTEXT_SIZE,
) -> tuple[str, list[CharacterRelation]]:
    batch_answers: list[str] = []
    all_relations: list[CharacterRelation] = []
    batches = [contexts[i : i + batch_size] for i in range(0, len(contexts), batch_size)]

    for index, batch in enumerate(batches, start=1):
        context = "\n\n".join(f"片段 {i + 1}: {text}" for i, text in enumerate(batch))
        answer, relations = call_glm_for_relations(
            api_key,
            context,
            question,
            batch_label=f"（第 {index}/{len(batches)} 批）",
        )
        if answer:
            batch_answers.append(answer)
        all_relations.extend(relations)

    candidates = merge_relations_locally(all_relations)
    if not candidates:
        return "召回片段中没有抽取到明确的人物关系。", []

    try:
        final_answer, final_relations = call_glm_with_prompt(
            api_key,
            build_merge_prompt(question=question, batch_answers=batch_answers, relations=candidates),
        )
    except Exception:
        final_answer = "已根据各批次召回片段合并人物关系，但最终汇总模型调用失败，关系图使用批次抽取结果生成。"
        final_relations = candidates
    return final_answer, merge_relations_locally(final_relations or candidates)


def _wrap_text(text: str, limit: int) -> list[str]:
    text = " ".join(text.replace("\n", " ").split())
    if not text:
        return [""]
    lines: list[str] = []
    current = ""
    for char in text:
        if len(current) >= limit:
            lines.append(current)
            current = char
        else:
            current += char
    if current:
        lines.append(current)
    return lines


def _split_label(text: str, limit: int = 9, max_lines: int = 2) -> list[str]:
    text = text.strip()
    if len(text) <= limit:
        return [text]
    lines = [text[i : i + limit] for i in range(0, min(len(text), limit * max_lines), limit)]
    if len(text) > limit * max_lines:
        lines[-1] = lines[-1][:-1] + "…"
    return lines


def _legend_lines(rel: CharacterRelation, index: int) -> list[str]:
    summary = f"{index}. {rel.source} - {rel.target}：{rel.relation}"
    evidence = f"证据：{rel.evidence}" if rel.evidence else ""
    lines = _wrap_text(summary, 40)
    if evidence:
        lines.extend(_wrap_text(evidence, 46)[:3])
    return lines


def render_relation_svg(relations: list[CharacterRelation]) -> str:
    graph_width = 980
    legend_width = 720
    top = 90
    node_w = 150
    node_h = 42
    line_h = 18
    legend_gap = 12
    legend_blocks = [_legend_lines(rel, index) for index, rel in enumerate(relations, start=1)]
    legend_height = sum(len(lines) * line_h + legend_gap for lines in legend_blocks)
    graph_height = top + max(1, math.ceil(len({r.source for r in relations} | {r.target for r in relations}) / 4)) * 130
    height = max(760, top + legend_height + 64, graph_height)
    width = graph_width + legend_width
    people = sorted({r.source for r in relations} | {r.target for r in relations})

    if not people:
        return _empty_svg(width, height)

    cols = max(3, min(5, math.ceil(math.sqrt(len(people)))))
    rows = math.ceil(len(people) / cols)
    x_gap = (graph_width - 120 - node_w) / max(cols - 1, 1)
    y_gap = (height - top - 120 - node_h) / max(rows - 1, 1)
    positions: dict[str, tuple[float, float]] = {}
    for index, name in enumerate(people):
        row, col = divmod(index, cols)
        x = 48 + col * x_gap
        y = top + row * y_gap
        if row % 2 == 1:
            x += min(36, x_gap * 0.16)
        positions[name] = (x, y)

    edges = []
    for index, rel in enumerate(relations, start=1):
        x1, y1 = positions[rel.source]
        x2, y2 = positions[rel.target]
        sx, sy = x1 + node_w / 2, y1 + node_h / 2
        tx, ty = x2 + node_w / 2, y2 + node_h / 2
        mx, my = (sx + tx) / 2, (sy + ty) / 2
        edges.append(
            f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" '
            'stroke="#64748b" stroke-width="1.35" stroke-opacity="0.65" marker-end="url(#arrow)" />'
            f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="12" fill="#ffffff" stroke="#64748b" stroke-width="1" />'
            f'<text x="{mx:.1f}" y="{my + 4:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">{index}</text>'
        )

    nodes = []
    for name, (x, y) in positions.items():
        safe_title = html.escape(name)
        lines = _split_label(name)
        text_y = y + 18 if len(lines) == 1 else y + 14
        text = "".join(
            f'<tspan x="{x + node_w / 2:.1f}" dy="{0 if i == 0 else 16}">{html.escape(line)}</tspan>'
            for i, line in enumerate(lines)
        )
        nodes.append(
            f'<g><title>{safe_title}</title>'
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{node_w}" height="{node_h}" rx="6" fill="#ffffff" stroke="#2563eb" stroke-width="2" />'
            f'<text x="{x + node_w / 2:.1f}" y="{text_y:.1f}" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">{text}</text>'
            '</g>'
        )

    legend_x = graph_width + 28
    legend_items = []
    y = top + 28
    for lines in legend_blocks:
        tspans = "".join(
            f'<tspan x="{legend_x:.1f}" dy="{0 if i == 0 else line_h}">{html.escape(line)}</tspan>'
            for i, line in enumerate(lines)
        )
        legend_items.append(f'<text x="{legend_x:.1f}" y="{y:.1f}" font-size="13" fill="#0f172a">{tspans}</text>')
        y += len(lines) * line_h + legend_gap

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="#64748b" />
  </marker>
</defs>
<rect width="100%" height="100%" fill="#f8fafc" />
<text x="32" y="48" font-size="28" font-weight="800" fill="#0f172a">Character Relationship Graph</text>
<text x="32" y="72" font-size="13" fill="#64748b">边上的编号对应右侧关系列表，右侧文本已自动换行。</text>
<line x1="{graph_width}" y1="24" x2="{graph_width}" y2="{height - 24}" stroke="#cbd5e1" />
<text x="{legend_x:.1f}" y="48" font-size="20" font-weight="800" fill="#0f172a">关系列表</text>
<text x="{legend_x:.1f}" y="72" font-size="12" fill="#64748b">下载 SVG 后可放大查看完整内容</text>
{"".join(edges)}
{"".join(nodes)}
{"".join(legend_items)}
</svg>"""


def _empty_svg(width: int, height: int) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#f8fafc" />
<text x="50%" y="50%" text-anchor="middle" font-size="22" fill="#475569">No clear character relationship was extracted.</text>
</svg>"""


def save_relation_image(relations: list[CharacterRelation]) -> str:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"relation-{uuid4().hex}.svg"
    path = STATIC_DIR / filename
    path.write_text(render_relation_svg(relations), encoding="utf-8")
    return f"/static/{filename}"


def analyze_relations(
    *,
    question: str,
    document_id: str | None = None,
    file_path: str | None = None,
    top_k: int,
    rebuild: bool,
) -> RelationGraphResponse:
    api_key = get_api_key()
    db_path = db_path_for_document(document_id) if document_id else DEFAULT_DB_PATH
    db, _ = load_or_create_vectorstore(
        api_key=api_key,
        file_path=file_path,
        db_path=db_path,
        rebuild=rebuild,
    )
    docs = retrieve_contexts(db, question, top_k)
    contexts = [doc.page_content for doc in docs]

    answer, relations = summarize_relations_in_batches(api_key=api_key, contexts=contexts, question=question)
    image_url = save_relation_image(relations)
    return RelationGraphResponse(answer=answer, relations=relations, contexts=contexts, image_url=image_url)
