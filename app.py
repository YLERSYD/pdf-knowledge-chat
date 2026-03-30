"""
app.py —— Streamlit 网页版 AI 文档问答助手

运行方式：streamlit run app.py
"""

import os
import sys
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

CHROMA_DIR      = os.getenv("CHROMA_DB_DIR", "./chroma_db")
MODEL_NAME      = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

SYSTEM_PROMPT = """你是一位专业的文档阅读助手。请严格根据下方"参考内容"来回答用户的问题。

规则：
- 只使用参考内容中提到的信息来回答。
- 如果参考内容中没有足够的信息，请如实说"根据提供的文档，我没有找到相关信息"，不要猜测或编造。
- 回答要清晰、简洁，必要时可分点说明。
- 用中文回答（除非用户用其他语言提问）。

参考内容：
{context}"""

# ── 页面配置 ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI 文档助手",
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── 侧边栏 ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ 设置")
    st.markdown("---")

    # API Key 输入（支持运行时配置，优先级高于 .env）
    api_key_input = st.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="也可以在 .env 文件中配置",
    )
    if api_key_input:
        os.environ["OPENAI_API_KEY"] = api_key_input

    model_choice = st.text_input(
        "模型 / 端点 ID",
        value=os.getenv("OPENAI_MODEL", ""),
        help="填入模型名或火山引擎端点ID（ep-xxxxxx），默认读取 .env 中的 OPENAI_MODEL",
    )

    top_k = st.slider(
        "检索段落数量",
        min_value=2,
        max_value=10,
        value=5,
        help="每次检索从知识库中取出的相关段落数，越多上下文越丰富，但会增加 token 消耗",
    )

    st.markdown("---")
    st.markdown("**使用步骤**")
    st.markdown("""
1. 填入 OpenAI API Key  
2. 先运行 `python ingest.py` 构建知识库  
3. 在此界面提问即可  
""")

    if st.button("🗑️ 清空对话记录"):
        st.session_state.messages = []
        st.rerun()


# ── 主界面标题 ────────────────────────────────────────────────────────────────
st.title("📚 AI 文档知识库助手")
st.caption("基于你上传的 PDF 文档，由 AI 精准检索并回答")

# ── 状态检查 ─────────────────────────────────────────────────────────────────
def db_ready() -> bool:
    return os.path.exists(CHROMA_DIR) and len(os.listdir(CHROMA_DIR)) > 0

if not db_ready():
    st.error("⚠️ 尚未构建知识库！请先在终端运行：`python ingest.py`", icon="🚨")
    st.stop()

if not os.getenv("OPENAI_API_KEY", "").strip():
    st.warning("请在左侧侧边栏填入 OpenAI API Key", icon="🔑")
    st.stop()


# ── 加载 QA 链（缓存，仅初始化一次）────────────────────────────────────────
@st.cache_resource(show_spinner="正在加载知识库...")
def _make_embeddings():
    if EMBEDDING_MODEL.startswith("local:"):
        m = EMBEDDING_MODEL[6:] or "BAAI/bge-small-zh-v1.5"
        return HuggingFaceEmbeddings(model_name=m)
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def load_qa_chain(model: str, k: int):
    embeddings = _make_embeddings()
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": k * 4},
    )
    llm = ChatOpenAI(model_name=model, temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
    ])

    class _Chain:
        def invoke(self, inputs):
            question = inputs["input"]
            docs = retriever.invoke(question)
            context = "\n\n".join(d.page_content for d in docs)
            messages = prompt.format_messages(context=context, input=question)
            response = llm.invoke(messages)
            return {"answer": response.content, "context": docs}

    return _Chain()


# ── 对话历史 ─────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# 渲染历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📄 查看参考来源", expanded=False):
                for src in msg["sources"]:
                    st.markdown(f"- **{src['file']}** — 第 {src['page']} 页")
                    st.caption(src["snippet"])


# ── 用户输入 ─────────────────────────────────────────────────────────────────
user_input = st.chat_input("请输入你的问题，例如：什么是反向传播算法？")

if user_input:
    # 显示用户消息
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 生成回答
    with st.chat_message("assistant"):
        with st.spinner("正在检索文档并生成回答..."):
            try:
                qa = load_qa_chain(model_choice, top_k)
                result = qa.invoke({"input": user_input})
                answer = result["answer"]
                raw_sources = result.get("context", [])

                # 整理参考来源（去重）
                seen = set()
                sources = []
                for doc in raw_sources:
                    src  = doc.metadata.get("source", "未知")
                    page = int(doc.metadata.get("page", 0)) + 1
                    label = f"{os.path.basename(src)}|{page}"
                    if label not in seen:
                        seen.add(label)
                        sources.append({
                            "file": os.path.basename(src),
                            "page": page,
                            "snippet": doc.page_content[:200].replace("\n", " ") + "...",
                        })

                st.markdown(answer)
                if sources:
                    with st.expander("📄 查看参考来源", expanded=False):
                        for src in sources:
                            st.markdown(f"- **{src['file']}** — 第 {src['page']} 页")
                            st.caption(src["snippet"])

                # 存入历史
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except Exception as e:
                err_msg = f"❌ 请求失败：{e}"
                st.error(err_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": err_msg,
                    "sources": [],
                })
