"""
AI 知识库助手 - Streamlit Web 界面
基于 RAG（检索增强生成）技术，让你对自己的文档进行问答
"""

import os
import tempfile
import streamlit as st

from config import DATA_DIR, CHROMA_DIR, LLM_API_KEY
from rag_pipeline import (
    add_documents_to_db,
    create_qa_chain,
    ask_question,
    get_vector_store,
)

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="AI 知识库助手",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 侧边栏：API 配置 + 文件上传
# ============================================================
with st.sidebar:
    st.title("📚 AI 知识库助手")
    st.markdown("---")

    # API Key 配置（从 .env 读取，也可在界面中手动输入）
    st.subheader("🔑 API 配置")
    api_key = st.text_input(
        "LLM API Key",
        value=LLM_API_KEY,
        type="password",
        help="留空则从 .env 文件读取。推荐使用 DeepSeek（便宜、国内可用）",
    )
    if api_key:
        # 如果用户输入了 API Key，覆盖配置
        os.environ["LLM_API_KEY"] = api_key

    st.markdown("---")

    # 文件上传区
    st.subheader("📄 上传文档")
    uploaded_files = st.file_uploader(
        "支持 PDF / TXT / MD 格式",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="上传你想让 AI 学习的文档",
    )

    if uploaded_files:
        if st.button("🚀 导入文档到知识库", type="primary"):
            with st.spinner("正在处理文档..."):
                # 把上传的文件保存到临时目录，然后加载到知识库
                saved_paths = []
                for f in uploaded_files:
                    # 确保 data 目录存在
                    os.makedirs(DATA_DIR, exist_ok=True)
                    save_path = os.path.join(DATA_DIR, f.name)
                    with open(save_path, "wb") as fp:
                        fp.write(f.getbuffer())
                    saved_paths.append(save_path)

                try:
                    add_documents_to_db(saved_paths)
                    st.success(f"✅ 成功导入 {len(uploaded_files)} 个文件！")
                    # 更新知识库状态
                    st.session_state["vectordb_ready"] = True
                except Exception as e:
                    st.error(f"❌ 导入失败：{str(e)}")

    st.markdown("---")

    # 显示知识库状态
    st.subheader("📊 知识库状态")
    chroma_dir = CHROMA_DIR
    if os.path.exists(chroma_dir) and os.listdir(chroma_dir):
        st.success("✅ 知识库已就绪")
        st.session_state["vectordb_ready"] = True
    else:
        st.info("📭 知识库为空，请上传文档")
        st.session_state["vectordb_ready"] = False

    # 清空知识库按钮
    if st.button("🗑️ 清空知识库", help="删除所有已导入的文档向量"):
        import shutil
        if os.path.exists(chroma_dir):
            shutil.rmtree(chroma_dir)
            st.session_state["vectordb_ready"] = False
            st.rerun()

    st.markdown("---")
    st.caption("💡 提示：使用 DeepSeek 或 SiliconFlow API 在国内可直接访问")


# ============================================================
# 主界面：聊天区
# ============================================================
st.title("💬 对话你的知识库")

# 初始化聊天历史
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # 如果消息中有引用的文档，显示来源
        if "sources" in msg and msg["sources"]:
            with st.expander("📎 查看引用来源"):
                for i, doc in enumerate(msg["sources"], 1):
                    source = doc.metadata.get("source", "未知来源")
                    st.text(f"[来源 {i}] {source}")
                    st.text(doc.page_content[:200] + "...")

# 聊天输入框
if prompt := st.chat_input("输入你的问题..."):
    # 检查是否有 API Key
    current_key = os.environ.get("LLM_API_KEY", LLM_API_KEY)
    if not current_key:
        st.error("⚠️ 请先在侧边栏配置 LLM API Key，或在 .env 文件中设置")
        st.stop()

    # 把用户消息加到聊天记录
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 检查知识库是否有数据
    if not st.session_state.get("vectordb_ready", False):
        st.warning("⚠️ 知识库为空，请先在侧边栏上传文档")
        st.stop()

    # AI 回复
    with st.chat_message("assistant"):
        with st.spinner("🤔 思考中..."):
            try:
                # 构建问答链
                qa_chain = create_qa_chain()

                # 提问
                result = ask_question(qa_chain, prompt)

                answer = result["answer"]
                sources = result["source_documents"]

                st.markdown(answer)

                # 显示引用来源
                if sources:
                    with st.expander("📎 查看引用来源"):
                        for i, doc in enumerate(sources, 1):
                            source = doc.metadata.get("source", "未知来源")
                            st.text(f"[来源 {i}] {source}")
                            st.text(doc.page_content[:300] + "...")

                # 保存到聊天记录
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except Exception as e:
                error_msg = str(e)
                st.error(f"❌ 出错了：{error_msg}")
                if "API key" in error_msg.lower() or "401" in error_msg:
                    st.info("💡 请检查你的 API Key 是否正确，以及账户是否有余额")

# 首次访问提示
if not st.session_state.messages:
    st.info("👋 欢迎使用 AI 知识库助手！\n\n先在左侧侧边栏上传文档，然后在这里提问。")
