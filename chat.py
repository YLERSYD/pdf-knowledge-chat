"""
chat.py —— 命令行对话界面

功能：基于本地 ChromaDB 向量库，回答用户关于 PDF 文档的问题。
运行方式：python chat.py
"""

import os
import sys
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

CHROMA_DIR      = os.getenv("CHROMA_DB_DIR", "./chroma_db")
MODEL_NAME      = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# 系统提示词：让 AI 严格依据文档回答，杜绝幻觉
SYSTEM_PROMPT = """你是一位专业的文档阅读助手。请严格根据下方"参考内容"来回答用户的问题。

规则：
- 只使用参考内容中提到的信息来回答。
- 如果参考内容中没有足够的信息，请如实说"根据提供的文档，我没有找到相关信息"，不要猜测或编造。
- 回答要清晰、简洁，必要时可分点说明。
- 用中文回答（除非用户用其他语言提问）。

参考内容：
{context}"""


def check_db_exists():
    """检查向量数据库是否已构建。"""
    return os.path.exists(CHROMA_DIR) and len(os.listdir(CHROMA_DIR)) > 0


def _make_embeddings():
    if EMBEDDING_MODEL.startswith("local:"):
        model = EMBEDDING_MODEL[6:] or "BAAI/bge-small-zh-v1.5"
        return HuggingFaceEmbeddings(model_name=model)
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def create_qa_chain():
    """初始化检索问答链。"""
    embeddings = _make_embeddings()
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",          # MMR 算法：在相关性和多样性间取平衡
        search_kwargs={"k": 5, "fetch_k": 20},
    )

    llm = ChatOpenAI(model_name=MODEL_NAME, temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
    ])

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, combine_docs_chain)


def format_sources(source_docs) -> str:
    """格式化参考来源信息。"""
    seen = set()
    lines = []
    for doc in source_docs:
        source = doc.metadata.get("source", "未知文件")
        page   = doc.metadata.get("page", 0)
        label  = f"{os.path.basename(source)}  第 {int(page) + 1} 页"
        if label not in seen:
            seen.add(label)
            lines.append(f"  • {label}")
    return "\n".join(lines)


def main():
    # 检查 API Key
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key.startswith("sk-你的"):
        print("❌ 请先在 .env 文件中配置 OPENAI_API_KEY")
        sys.exit(1)

    # 检查数据库
    if not check_db_exists():
        print("❌ 未找到向量数据库，请先运行：python ingest.py")
        sys.exit(1)

    print("=" * 55)
    print("  📚 AI 文档问答助手（命令行版）")
    print("  输入问题后按 Enter，输入 'quit' 退出")
    print("=" * 55)
    print("\n⏳ 正在加载知识库，请稍候...")

    try:
        qa_chain = create_qa_chain()
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        sys.exit(1)

    print("✅ 知识库已就绪，开始提问！\n")

    while True:
        try:
            question = input("你：").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 再见！")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "退出", "q"):
            print("👋 再见！")
            break

        print("\n⏳ 正在检索文档并生成回答...\n")
        try:
            result = qa_chain.invoke({"input": question})
            answer = result["answer"]
            sources = result.get("context", [])

            print(f"助手：{answer}")
            if sources:
                print(f"\n📄 参考来源：\n{format_sources(sources)}")
            print("\n" + "─" * 50 + "\n")

        except Exception as e:
            print(f"❌ 请求失败: {e}\n")


if __name__ == "__main__":
    main()
