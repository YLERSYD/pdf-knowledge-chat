# 📚 AI 文档知识库助手

基于 **RAG（检索增强生成）** 架构，让 AI 专注于你的 PDF 文档回答问题。  
支持几百页的书籍，AI 只从你提供的文档中检索答案，不胡乱编造。

---

## 工作原理

```
你的 PDF
   ↓ 拆分成小块（chunk）
   ↓ 向量化（本地 BAAI/bge-small-zh 模型，免费）
   ↓ 存入本地向量数据库（ChromaDB）
         ↓
用户提问 → 检索最相关的段落 → 传给 豆包/Doubao API → 生成回答
```

---

## 环境要求

- Python 3.10+（已用 Anaconda 3.12 验证）
- 火山引擎方舟账号（[https://console.volcengine.com/ark](https://console.volcengine.com/ark)）

---

## 首次安装（只需做一次）

### 第一步：安装 Python 依赖

```bash
D:/ANACONDA3/python.exe -m pip install langchain langchain-community langchain-openai langchain-chroma langchain-huggingface langchain-text-splitters chromadb pypdf python-dotenv streamlit openai tiktoken sentence-transformers
```

### 第二步：配置 API Key 和模型

编辑 `.env` 文件（已存在），确认以下内容正确：

```
OPENAI_API_KEY=你的火山引擎ARK_API_KEY
OPENAI_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
OPENAI_MODEL=ep-m-20251206135428-q9pvv      ← 你的豆包对话端点ID
EMBEDDING_MODEL=local:BAAI/bge-small-zh-v1.5
CHROMA_DB_DIR=./chroma_db
PDF_DIR=.
```

> **获取 API Key 和端点 ID：**
> 1. 登录 [https://console.volcengine.com/ark](https://console.volcengine.com/ark)
> 2. 「API Key 管理」→ 创建并复制 Key
> 3. 「模型推理」→「在线推理」→ 找到你的 Doubao 端点，复制端点 ID

### 第三步：构建知识库（向量化 PDF，只需一次）

将 PDF 文件放入本目录，然后运行：

```bash
D:/ANACONDA3/python.exe ingest.py
```

看到 `✅ 向量数据库已保存至: ./chroma_db` 即表示成功。  
首次运行会自动下载本地 Embedding 模型（约 100MB），之后无需重新下载。

---

## 日常使用

每次使用只需运行一条命令：

**网页界面（推荐）：**

```bash
D:/ANACONDA3/python.exe -m streamlit run app.py
```

浏览器自动打开 `http://localhost:8501`，直接在输入框提问即可。

**命令行界面（轻量）：**

```bash
D:/ANACONDA3/python.exe chat.py
```

---

## 增加新文档

1. 将新的 PDF 文件放入本目录
2. 重新运行 `D:/ANACONDA3/python.exe ingest.py`（自动覆盖重建，旧问答记录不影响）
3. 刷新网页即可对新文档提问

---

## 目录结构

```
my_ai/
├── *.pdf                 ← 你的 PDF 文档（可放多个）
├── requirements.txt      ← Python 依赖列表
├── .env                  ← API Key 和配置（勿上传 Git）
├── .env.example          ← 配置模板
├── ingest.py             ← 构建向量数据库（首次/新增文档时运行）
├── chat.py               ← 命令行对话界面
├── app.py                ← 网页对话界面
└── chroma_db/            ← 向量数据库（自动生成，勿删除）
```

---

## 费用说明

| 计费项 | 说明 |
|--------|------|
| Embedding 向量化 | **免费**，本地运行 |
| 构建知识库（ingest.py） | **免费**，只用本地 Embedding |
| 每次提问（对话模型） | 约 ¥0.002~0.006 / 次（不到一分钱） |

Doubao-Pro-32k 定价：输入 ¥0.0008/千token，输出 ¥0.002/千token。  
新用户有免费体验金，日常学习使用几乎感觉不到费用。

---

## 常见问题

| 问题 | 解决方法 |
|------|---------|
| `❌ 未找到向量数据库` | 先运行 `python ingest.py` |
| `AuthenticationError` | 检查 `.env` 中的 API Key 是否正确 |
| `RateLimitError` | OpenAI 账户额度不足，请充值 |
| 回答不准确 | 尝试把 `requirements.txt` 中模型改为 `gpt-4o` |
| 处理 PDF 很慢 | 正常，几百页书籍需要 2-5 分钟，只需构建一次 |

---

## 费用参考（OpenAI）

- **构建阶段**（`ingest.py`）：约 $0.002 / 100页（使用 `text-embedding-3-small`）
- **问答阶段**（每次提问）：约 $0.001–0.01（取决于模型和段落长度）

---

## 进阶配置

在 `.env` 中可自定义：

```
OPENAI_MODEL=gpt-4o          # 换更强的模型
CHUNK_SIZE=1000              # 文本块大小（字符数）
```

如使用国内代理，取消注释并设置：

```
OPENAI_BASE_URL=https://你的代理地址/v1
```
