"""
RAG 管道核心模块 - AI 知识库助手
"""

import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from config import BASE_DIR, DATA_DIR, CHROMA_DIR


# ============================================================
# 配置：API Key 从环境变量动态读取
# 这样用户在 Streamlit 界面输入 Key 后能立即生效
# ============================================================

def _get_llm_config():
    """读取 LLM 配置（支持运行时动态修改）"""
    return {
        "api_key": os.environ.get("LLM_API_KEY", ""),
        "base_url": os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1"),
        "model": os.environ.get("LLM_MODEL", "deepseek-chat"),
    }


# ============================================================
# 文档加载
# ============================================================

def load_document(file_path: str):
    """根据文件扩展名加载文档"""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext in (".txt", ".md"):
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"不支持的文件格式: {ext}")
    return loader.load()


# ============================================================
# 文本切分
# ============================================================

def split_documents(documents, chunk_size=500, chunk_overlap=50):
    """把文档切成小块"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],
    )
    return text_splitter.split_documents(documents)


# ============================================================
# 嵌入模型（本地运行，无需联网）
# ============================================================

def get_embedding_model():
    """使用 all-MiniLM-L6-v2 本地嵌入模型"""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ============================================================
# 向量数据库
# ============================================================

def get_vector_store():
    """获取向量数据库"""
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=get_embedding_model(),
    )


def add_documents_to_db(file_paths: List[str]):
    """导入文件到知识库"""
    vectordb = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=get_embedding_model(),
    )
    all_chunks = []
    for fp in file_paths:
        print(f"  加载: {fp}")
        docs = load_document(fp)
        chunks = split_documents(docs)
        print(f"  切分成 {len(chunks)} 段")
        all_chunks.extend(chunks)
    if all_chunks:
        vectordb.add_documents(all_chunks)
        print(f"  OK, 共 {len(all_chunks)} 段")
    return vectordb


# ============================================================
# 问答链（RAG 核心）
# ============================================================

def create_qa_chain():
    """构建 RAG 问答链"""
    cfg = _get_llm_config()

    if not cfg["api_key"]:
        raise ValueError("请在 .env 文件中配置 LLM_API_KEY，或在侧边栏输入")

    llm = ChatOpenAI(
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
        model=cfg["model"],
        temperature=0.3,
        max_tokens=2048,
    )

    vectordb = get_vector_store()
    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是知识库问答助手。请基于检索到的文档内容回答问题。\n"
            "如果找不到相关信息，请说文档中没有找到。\n"
            "不要编造。请用中文回答。\n\n"
            "检索到的内容：\n{context}",
        ),
        ("human", "{input}"),
    ])

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, combine_docs_chain)


def ask_question(qa_chain, question: str) -> dict:
    """提问"""
    result = qa_chain.invoke({"input": question})
    return {
        "answer": result["answer"],
        "source_documents": result.get("context", []),
    }


# ============================================================
# 测试入口
# ============================================================

if __name__ == "__main__":
    print("=" * 50)
    print("RAG 管道 - 组件测试")
    print("=" * 50)

    print("\n[1] 嵌入模型...")
    emb = get_embedding_model()
    v = emb.embed_query("测试")
    print(f"  向量维度: {len(v)}")

    print("\n[2] 知识库状态...")
    if os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        print(f"  已有知识库")
    else:
        print(f"  为空，请通过 Web 界面上传文档")

    print("\n启动: streamlit run app.py")
