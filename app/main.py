from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from app.retrieval import (
        DEFAULT_DB_PATH,
        PROJECT_ROOT,
        UPLOAD_DIR,
        create_vectorstore_from_text,
        db_path_for_document,
        load_or_create_vectorstore,
        upload_path_for_document,
    )
    from app.schemas import BuildIndexRequest, BuildIndexResponse, RelationGraphRequest, RelationGraphResponse
    from app.services import analyze_relations, get_api_key
else:
    from .retrieval import (
        DEFAULT_DB_PATH,
        PROJECT_ROOT,
        UPLOAD_DIR,
        create_vectorstore_from_text,
        db_path_for_document,
        load_or_create_vectorstore,
        upload_path_for_document,
    )
    from .schemas import BuildIndexRequest, BuildIndexResponse, RelationGraphRequest, RelationGraphResponse
    from .services import analyze_relations, get_api_key


app = FastAPI(title="Novel Relationship Assistant", version="0.4.0")
PROJECT_ROOT.joinpath("static").mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=PROJECT_ROOT / "static"), name="static")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>小说人物关系助手</title>
  <style>
    body { margin: 0; font-family: system-ui, "Microsoft YaHei", sans-serif; background: #f8fafc; color: #0f172a; }
    main { max-width: 1120px; margin: 0 auto; padding: 32px 20px; }
    h1 { font-size: 32px; margin: 0 0 20px; }
    label { display: block; margin-top: 14px; font-weight: 700; }
    input, textarea { box-sizing: border-box; width: 100%; margin-top: 6px; padding: 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 16px; }
    textarea { min-height: 90px; resize: vertical; }
    button, .download { display: inline-flex; align-items: center; justify-content: center; margin-top: 16px; padding: 12px 18px; border: 0; border-radius: 8px; background: #2563eb; color: white; font-weight: 800; cursor: pointer; text-decoration: none; }
    .download { margin-left: 10px; background: #0f766e; }
    button:disabled { opacity: .55; cursor: wait; }
    section { margin-top: 28px; }
    img { width: 100%; max-width: 100%; border: 1px solid #cbd5e1; border-radius: 8px; background: white; }
    pre { white-space: pre-wrap; background: white; border: 1px solid #e2e8f0; padding: 14px; border-radius: 8px; }
  </style>
</head>
<body>
  <main>
    <h1>小说人物关系助手</h1>
    <label>上传小说 txt 文件</label>
    <input id="novelFile" type="file" accept=".txt,text/plain" />
    <label>问题</label>
    <textarea id="question">请根据召回片段总结主要人物关系。</textarea>
    <label>召回片段数量</label>
    <input id="topK" type="number" min="1" max="64" value="24" />
    <button id="run">生成关系图</button>
    <section id="output"></section>
  </main>
  <script>
    const button = document.querySelector("#run");
    const output = document.querySelector("#output");
    button.addEventListener("click", async () => {
      button.disabled = true;
      output.innerHTML = "<p>正在上传小说、构建索引并分批分析人物关系...</p>";
      try {
        const file = document.querySelector("#novelFile").files[0];
        if (!file) throw new Error("请先选择一个 txt 小说文件");

        const form = new FormData();
        form.append("file", file);
        const uploadResponse = await fetch("/api/upload-index", { method: "POST", body: form });
        const uploadData = await uploadResponse.json();
        if (!uploadResponse.ok) throw new Error(formatError(uploadData.detail || uploadData || "上传失败"));

        const response = await fetch("/api/relation-graph", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            document_id: uploadData.document_id,
            question: document.querySelector("#question").value,
            top_k: Number(document.querySelector("#topK").value || 24)
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(formatError(data.detail || data || "请求失败"));
        const downloadName = `relationship-${uploadData.document_id}.svg`;
        output.innerHTML = `
          <h2>回答</h2>
          <pre>${escapeHtml(data.answer)}</pre>
          <h2>关系图</h2>
          <a class="download" href="${data.image_url}" download="${downloadName}">下载关系图 SVG</a>
          <img src="${data.image_url}" alt="人物关系图" />
          <h2>关系数据</h2>
          <pre>${escapeHtml(JSON.stringify(data.relations, null, 2))}</pre>
        `;
      } catch (err) {
        output.innerHTML = `<pre>${escapeHtml(err.message)}</pre>`;
      } finally {
        button.disabled = false;
      }
    });
    function escapeHtml(text) {
      return String(text).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[ch]));
    }
    function formatError(value) {
      if (typeof value === "string") return value;
      if (Array.isArray(value)) {
        return value.map(item => {
          if (item && typeof item === "object") {
            const where = Array.isArray(item.loc) ? item.loc.join(".") : "";
            return [where, item.msg].filter(Boolean).join(": ");
          }
          return String(item);
        }).join("\\n");
      }
      if (value && typeof value === "object") {
        return value.message || value.msg || JSON.stringify(value, null, 2);
      }
      return String(value);
    }
  </script>
</body>
</html>
"""


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


async def read_uploaded_text(file: UploadFile) -> str:
    filename = file.filename or ""
    if not filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="Only .txt novel files are supported.")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is too large. Maximum size is 20 MB.")

    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise HTTPException(status_code=400, detail="Unsupported text encoding. Please upload UTF-8 or GB18030 txt.")

    if not text.strip():
        raise HTTPException(status_code=400, detail="Novel file is empty.")
    return text


@app.post("/api/upload-index", response_model=BuildIndexResponse)
async def upload_index(file: UploadFile = File(...)) -> BuildIndexResponse:
    document_id = uuid4().hex
    text = await read_uploaded_text(file)
    upload_path = upload_path_for_document(document_id)
    upload_path.parent.mkdir(parents=True, exist_ok=True)
    upload_path.write_text(text, encoding="utf-8")

    try:
        _, chunks = create_vectorstore_from_text(
            api_key=get_api_key(),
            text=text,
            source=file.filename or document_id,
            db_path=db_path_for_document(document_id),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return BuildIndexResponse(
        message="Novel uploaded and vector database created.",
        chunks=chunks,
        db_path=str(db_path_for_document(document_id)),
        document_id=document_id,
    )


@app.post("/api/index", response_model=BuildIndexResponse)
def build_index(request: BuildIndexRequest) -> BuildIndexResponse:
    try:
        _, chunks = load_or_create_vectorstore(
            api_key=get_api_key(),
            file_path=request.file_path,
            db_path=DEFAULT_DB_PATH,
            rebuild=request.rebuild,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return BuildIndexResponse(
        message="Vector database created." if chunks else "Local vector database loaded.",
        chunks=chunks,
        db_path=str(Path(DEFAULT_DB_PATH)),
    )


@app.post("/api/relation-graph", response_model=RelationGraphResponse)
def relation_graph(request: RelationGraphRequest) -> RelationGraphResponse:
    try:
        return analyze_relations(
            question=request.question,
            document_id=request.document_id,
            file_path=request.file_path,
            top_k=request.top_k,
            rebuild=request.rebuild,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001)
