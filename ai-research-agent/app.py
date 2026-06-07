"""
AI 调研助手 - Streamlit Web 界面
让 AI 自主搜索、阅读、分析、生成报告
"""

import os
import streamlit as st

from config import LLM_API_KEY
from research_agent import research_topic, ask_followup

st.set_page_config(
    page_title="AI 调研助手",
    page_icon="🔍",
    layout="wide",
)

# ============================================================
# 侧边栏
# ============================================================
with st.sidebar:
    st.title("🔍 AI 调研助手")
    st.caption("让 AI 帮你搜索、阅读、分析、写报告")

    st.markdown("---")
    st.subheader("🔑 API 配置")

    api_key = st.text_input(
        "LLM API Key",
        value=os.environ.get("LLM_API_KEY", LLM_API_KEY),
        type="password",
        help="也支持 DeepSeek / SiliconFlow",
    )
    if api_key:
        os.environ["LLM_API_KEY"] = api_key

    st.markdown("---")
    st.subheader("⚙️ 调研设置")

    depth = st.radio(
        "报告深度",
        options=["standard", "deep"],
        format_func=lambda x: "标准版（简洁摘要）" if x == "standard" else "深度版（详细分析）",
        index=0,
        help="深度版会读取更多资料并生成更详细的报告",
    )

    st.markdown("---")
    st.caption("💡 提示：输入你想调研的任何主题")

# ============================================================
# 主界面
# ============================================================
st.title("📋 AI 调研报告生成器")

# 初始化状态
if "research_result" not in st.session_state:
    st.session_state.research_result = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# 调研输入
col1, col2 = st.columns([4, 1])
with col1:
    topic = st.text_input(
        "输入调研主题",
        placeholder="例如：2026年大语言模型的最新进展、RAG技术在企业中的应用趋势...",
        label_visibility="collapsed",
    )
with col2:
    start_research = st.button("🚀 开始调研", type="primary", use_container_width=True)

# 开始调研
if start_research and topic:
    # 检查 API Key
    current_key = os.environ.get("LLM_API_KEY", LLM_API_KEY)
    if not current_key:
        st.error("⚠️ 请先在侧边栏配置 API Key")
        st.stop()

    with st.spinner("🤖 AI 正在搜索资料并分析..."):
        status_text = st.empty()
        status_text.info("📡 正在联网搜索...")

        try:
            result = research_topic(topic, depth=depth)

            if result["sources"]:
                status_text.success(f"✅ 已阅读 {len(result['sources'])} 个资料来源")
            else:
                status_text.warning("⚠️ 未找到相关资料")

            # 保存结果
            st.session_state.research_result = result
            st.session_state.messages = []

        except Exception as e:
            st.error(f"❌ 调研出错：{str(e)}")
            if "API key" in str(e).lower():
                st.info("💡 请检查 API Key 是否正确")

# 显示调研报告
if st.session_state.research_result:
    result = st.session_state.research_result

    # 报告标题
    st.markdown("---")
    st.subheader(f"📊 调研报告：{result.get('topic', topic)}")

    # 报告内容
    st.markdown(result["report"])

    # 参考资料折叠
    if result.get("sources"):
        with st.expander(f"📎 参考资料（共 {len(result['sources'])} 篇）"):
            for i, s in enumerate(result["sources"], 1):
                st.markdown(f"**{i}. {s['title']}**")
                st.markdown(f"   链接：[{s['url']}]({s['url']})")
                st.markdown(f"   摘要：{s.get('body', s.get('snippet', ''))[:200]}...")
                st.markdown("---")

    # 追问区域
    st.markdown("---")
    st.subheader("💬 追问")

    # 显示追问历史
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 追问输入
    question = st.chat_input("基于报告追问...")
    if question:
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("🤔 分析中..."):
                try:
                    answer = ask_followup(question, result)
                    st.markdown(answer)

                    st.session_state.messages.append({"role": "user", "content": question})
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"❌ 回答出错：{str(e)}")

    # 重新调研按钮
    if st.button("🔄 重新调研", type="secondary"):
        st.session_state.research_result = None
        st.session_state.messages = []
        st.rerun()

# 首次提示
elif not topic and not st.session_state.research_result:
    st.info("👋 欢迎使用 AI 调研助手！\n\n输入一个主题，AI 将自动完成：**搜索 → 阅读 → 分析 → 生成报告**\n\n例如：\n- 2026年AI Agent的最新发展\n- RAG技术在企业中的应用\n- 国产大模型对比分析\n\n左上角可配置 API Key 和选择报告深度。")
