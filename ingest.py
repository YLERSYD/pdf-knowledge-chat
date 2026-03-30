"""
ingest.py —— PDF 知识库构建脚本

功能：
  1. 扫描指定目录下所有 PDF 文件
  2. 逐页解析文本
  3. 将文本切割成带重叠的小块（chunk）
  4. 通过 OpenAI Embeddings 将每块转为向量
  5. 存入本地 ChromaDB 向量数据库

运行方式：
  python ingest.py
"""

import os
import glob
import sys
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# ── 配置项 ──────────────────────────────────────────────────────────────────
PDF_DIR    = os.getenv("PDF_DIR", ".")
CHROMA_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
CHUNK_SIZE      = 800   # 每个文本块的字符数（可调整）
CHUNK_OVERLAP   = 150   # 相邻块之间的重叠字符数（保证上下文连贯）
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
# ────────────────────────────────────────────────────────────────────────────


def find_pdfs(directory: str) -> list[str]:
    """递归查找目录中所有 PDF 文件。"""
    pattern = os.path.join(directory, "**", "*.pdf")
    files = glob.glob(pattern, recursive=True)
    # 同时检查根目录（非递归）
    root_files = glob.glob(os.path.join(directory, "*.pdf"))
    all_files = list(set(files + root_files))
    return sorted(all_files)


def load_pdfs(pdf_paths: list[str]):
    """加载所有 PDF 并返回文档列表。"""
    all_docs = []
    for path in pdf_paths:
        print(f"  📄 正在解析: {os.path.basename(path)}")
        try:
            loader = PyPDFLoader(path)
            docs = loader.load()
            print(f"     → 共 {len(docs)} 页")
            all_docs.extend(docs)
        except Exception as e:
            print(f"     ⚠️  跳过（解析失败）: {e}")
    return all_docs


def build_vector_store(docs, chroma_dir: str):
    """将文档切块、向量化，并存入 ChromaDB。"""
    print(f"\n✂️  正在切割文本（块大小={CHUNK_SIZE}，重叠={CHUNK_OVERLAP}）...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"   → 共生成 {len(chunks)} 个文本块")

    if EMBEDDING_MODEL.startswith("local:"):
        local_model = EMBEDDING_MODEL[6:] or "BAAI/bge-small-zh-v1.5"
        print(f"\n🔢 使用本地 Embedding 模型: {local_model}")
        print("   （首次运行需下载模型，约 100MB，请耐心等候）")
        embeddings = HuggingFaceEmbeddings(model_name=local_model)
    else:
        print(f"\n🔢 正在生成向量嵌入（模型: {EMBEDDING_MODEL}，请稍候）...")
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    # 如已存在旧数据库，先清除再重建（避免重复）
    if os.path.exists(chroma_dir):
        print(f"   ⚠️  检测到旧数据库，将覆盖重建：{chroma_dir}")
        import shutil
        shutil.rmtree(chroma_dir)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=chroma_dir,
    )
    print(f"\n✅ 向量数据库已保存至: {chroma_dir}")
    return vectorstore


def main():
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key.startswith("sk-你的"):
        print("❌ 错误：请在 .env 文件中设置有效的 OPENAI_API_KEY")
        sys.exit(1)

    print("=" * 55)
    print("  📚 AI 知识库构建工具 —— PDF 向量化")
    print("=" * 55)
    print(f"\n🔍 扫描目录: {os.path.abspath(PDF_DIR)}")

    pdf_files = find_pdfs(PDF_DIR)
    if not pdf_files:
        print("❌ 未找到任何 PDF 文件，请检查 PDF_DIR 配置。")
        sys.exit(1)

    print(f"   → 找到 {len(pdf_files)} 个 PDF 文件:")
    for f in pdf_files:
        size_mb = os.path.getsize(f) / 1024 / 1024
        print(f"     • {os.path.basename(f)} ({size_mb:.1f} MB)")

    print("\n📖 正在加载 PDF 内容...")
    docs = load_pdfs(pdf_files)

    if not docs:
        print("❌ 所有 PDF 解析失败，请检查文件是否损坏。")
        sys.exit(1)

    print(f"\n   → 总计加载 {len(docs)} 页内容")
    build_vector_store(docs, CHROMA_DIR)

    print("\n🎉 完成！现在可以运行以下命令开始对话：")
    print("   命令行模式：python chat.py")
    print("   网页模式：  streamlit run app.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
