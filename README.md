# 小说人物关系助手

一个基于 FastAPI、FAISS、智谱 embedding-2 和 glm-4-flash 的小说人物关系分析服务。

## 启动

```powershell
cd D:\VS\novel_assistant
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

`.env` 需要包含：

```text
ZHIPU_API_KEY=你的智谱 API Key
```

浏览器访问：

```text
http://127.0.0.1:8001
```

## API

### 健康检查

```http
GET /health
```

### 上传小说并构建索引

```http
POST /api/upload-index
Content-Type: multipart/form-data
```

字段：

```text
file: txt 小说文件
```

### 生成关系图

```http
POST /api/relation-graph
Content-Type: application/json
```

请求示例：

```json
{
  "document_id": "上传接口返回的 document_id",
  "question": "请根据召回片段总结主要人物关系。",
  "top_k": 6
}
```

## 生产部署注意事项

- 当前上传大小限制为 20 MB，只允许 `.txt`。
- 用户上传文件和向量库按 `document_id` 隔离，存放在项目内 `storage/uploads` 和 `storage/faiss_db`。
- 对公网开放时建议在反向代理层增加 HTTPS、请求体大小限制、访问频率限制和超时设置。
- 建议增加后台任务队列处理大文件建库，避免长请求占用 Web worker。
- 建议增加对象存储、数据库元数据、文件过期清理、用户鉴权和审计日志。
- 不要把 `.env` 提交到代码仓库。
