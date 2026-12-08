# MaintMate 详细运行说明

[返回 README](../README.md)

## 本地运行

以下命令默认在项目根目录执行（即同时包含 `app/` 和 `data/` 的目录）。

项目依赖记录在 requirements.txt。上传接口通过单独的 MinerU 环境调用解析器，配置方式见下文。

### 6.1 创建环境、安装依赖（Windows PowerShell）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

jieba 默认使用用户缓存目录，可用 XDG_CACHE_HOME 指定其他位置。
>
> ⚠️ 重排器初始化使用 `local_files_only=True`，因此需要提前将 `BAAI/bge-reranker-v2-m3` 模型下载到本机 Hugging Face 模型缓存；否则即使安装了 Python 依赖也可能无法启动。首次下载需要网络连接及相应的模型访问条件。

### 6.2 配置模型 API

在项目根目录创建 `.env`：

```dotenv
ZHIPU_API_KEY=替换为你自己的密钥
ZHIPU_LLM_MODEL=替换为你实际使用的智谱模型名称
```

源码中使用 `python-dotenv` 读取上述环境变量。**不要将真实 `.env`、API Key 上传到公开仓库。**

### 6.3 准备检索数据

使用自带的 MD380E 样例检索时，需要以下数据。只使用新上传手册时，样例文件可以省略。

- `data/processed/md380e/text_chunks.json`（供 BM25 使用）；
- 本地 Qdrant 索引：代码路径是 `data/qdtant/`，集合名是 `maitemate_chunks`（保留源码拼写）；
- 已缓存的 CrossEncoder 重排模型。

如果已有 `data/processed/md380e/structured_content.json`，可以从项目根目录执行：

```bash
python -m app.ingestion.chunker
```

这会生成或更新 `data/processed/md380e/text_chunks.json`。之后可在未同时运行 API 服务的情况下构建向量索引：

```bash
python -m app.retrieval.index_documents
```

> ⚠️ 索引脚本会调用在线 Embedding API，并产生调用成本。为避免本地 Qdrant 数据库被多个进程同时打开，索引前请先停止 API 服务。

MD380E 样例手册及其解析产物随本地工作区使用。新手册可通过上传接口解析与入库。

### 6.4 启动 API

```bash
python -m uvicorn app.api.main:app --reload
```

打开 http://127.0.0.1:8000/docs ，通过 Swagger UI 测试 `POST /chat`。

`--reload` 用于本地开发。服务重启后，SQLite 中已提交的会话可以继续使用。

### 6.5 示例请求

**首次请求：**

```json
{
  "session_id": null,
  "message": "MD380E 出现 Err16，应该怎么处理？"
}
```

成功后会收到服务器生成的会话 ID 和回答：

```json
{
  "session_id": "服务器生成的 UUID",
  "answer": "根据手册证据生成的回答（内容可能随模型结果变化）",
  "retrieval_attempts": 1,
  "sources": []
}
```

**第二轮**提交服务器返回的相同 `session_id`：

```json
{
  "session_id": "上一轮返回的 UUID",
  "message": "我是维修人员"
}
```

> 💡 新对话使用 `session_id: null`；已传入但不存在的会话 ID 返回 `404`。实际用户端应自动保存和携带 ID，不要求用户手工管理。

---


## 上传手册与 Agentic RAG

用 Python 3.12 安装 `requirements.txt`，配置 `.env` 中的智谱密钥与模型名。
Windows 本地运行可以复用已有 MinerU 4.0.12 环境。将 `MINERU_PYTHON` 设为该环境中
可启动的 `Scripts/python.exe`，并准备 MinerU 所需模型。重排模型默认读取本地缓存，
设置 `RERANKER_ALLOW_DOWNLOAD=1` 可下载权重。

```powershell
python -m uvicorn app.api.main:app
curl.exe -F "file=@manual.pdf" http://localhost:8000/documents/upload
```

- `GET /documents/{document_id}` 查询状态，成功时返回 `ready`。
- `POST /chat` 接受 `{"message":"Err16 是什么？","document_id":"<上传返回的 UUID>"}`。
  继续对话时传 `session_id`。会话绑定手册，换手册需新建会话。省略文档 ID 使用 MD380E 样例范围。
- `POST /documents/{document_id}/retry` 重试失败任务。
- `DELETE /documents/{document_id}` 清除文件与向量。已删除的手册无法继续问答。

上传限 25 MiB。服务以单实例运行，串行解析，最多接受 4 个处理或排队中的任务，重启时把中断任务标为失败。SQLite
保存文档状态、会话快照与消息，文档目录保存结构化 JSON 和 BM25 的输入，Qdrant 保存向量。
Dense 和 BM25 使用同一手册范围与 Chunk ID。混合检索、RRF 和重排结束后，Agent
判断证据。依据不足时补充查询关键词并重检一次，合并候选后重新排序。第二次判断仍不足时
返回证据不足。响应返回候选来源、页码和检索次数，原文片段按现有权限判断提供。

```powershell
docker compose up --build
```

Compose 的 API 端口为 8001，配置独立 Qdrant、模型缓存卷和文档数据卷。
初次启动需要可下载的模型与有效的智谱配置。若要在 Compose 使用旧手册，先备好
`data/processed/md380e/text_chunks.json`，启动后执行
`docker compose exec api python -m app.retrieval.index_documents` 建立容器的样例向量。
单机部署使用单个 API worker。

```powershell
python -m pip install pytest
python -m pytest -q app/api/test_documents.py app/agent/test_evidence_retry.py
python -m app.evaluation.retrieval_eval
```

上传回归使用模拟的 MinerU 输出及 Embedding 和真实本地 Qdrant，覆盖双文档隔离、失败与删除。
检索评测分别报告重排前后 MRR@5、按现有关键词标注计算的 Recall@5。


## 故障排查报告

使用现有聊天返回的 session_id 请求报告。

```powershell
curl.exe "http://localhost:8001/conversations/你的会话ID/report" -o troubleshooting-report.md
```

接口即时读取已保存的 AgentState，返回 UTF-8 Markdown（text/markdown）。
报告在内存生成，通过响应下载到上述命令所在目录，服务器与数据库不额外保存报告。
生成过程不调用 LLM，不推进对话。报告包含设备和故障信息、已执行步骤、
反馈结果、检索原文和页码、待确认步骤及后续建议。只有反馈历史算作已执行记录。
缺失信息标记为“未提供”，无检索证据时不添加引用。
没有明确解决反馈时标记尚未解决或尚未确认解决。
会话不存在返回 404，状态数据格式异常返回 422。

本地开发可以启动 python -m uvicorn app.api.main:app 后在 8000 端口访问。
容器部署修改代码后执行 docker compose up -d --build api，在 8001/docs
调用 GET /conversations/{session_id}/report。

```powershell
python -m pytest -q app/agent/test_report.py app/api/test_chat_sessions.py app/api/test_chat_errors.py
```

这些测试使用本地构造的 AgentState 和会话读取替身，不依赖在线模型。

报告的每项当前结果取历史列表中同一步骤的最后一条反馈，有 step_id 时按编号归组，否则按动作文本归组。原始反馈历史同时保留。单步 resolved 仅表示该步骤记录了故障解决反馈，整体仍待确认；其他步骤存在最新未解决反馈时，整体标为尚未解决。
