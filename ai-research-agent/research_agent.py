import re  
import os
import requests
from bs4 import BeautifulSoup

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


def get_llm(temperature=0.3):
    ak = os.environ.get("LLM_API_KEY", LLM_API_KEY)
    bu = os.environ.get("LLM_BASE_URL", LLM_BASE_URL)
    md = os.environ.get("LLM_MODEL", LLM_MODEL)
    if not ak:
        raise ValueError("请在 .env 中配置 LLM_API_KEY")
    return ChatOpenAI(api_key=ak, base_url=bu, model=md, temperature=temperature, max_tokens=4096)


def search_web(query, max_results=5):
    """?????Bing -> DuckDuckGo -> ?????"""
    # ????"2025?"???????Bing????????
    query = re.sub(r"^(\d{4})年(.+)", r"\2 \1年", query)
    if len(query) > 50:
        parts = [w for w in query.replace(",", " ").split() if len(w) > 1]
        query = " ".join(parts[:8])

    # ??1: Bing?????? cn.bing.com?
    for bing_url in ["https://cn.bing.com/search", "https://www.bing.com/search"]:
        try:
            hdrs = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
            rp = requests.get(bing_url, params={"q": query, "count": max_results}, headers=hdrs, timeout=10)
            sp = BeautifulSoup(rp.text, "html.parser")
            rs = []
            for el in sp.select("li.b_algo"):
                a = el.select_one("h2 a")
                sn = el.select_one(".b_caption p")
                if a:
                    rs.append({"title": a.get_text(strip=True), "url": a.get("href", ""), "body": sn.get_text(strip=True) if sn else ""})
                    if len(rs) >= max_results:
                        break
            if rs:
                return rs
        except:
            continue

    # ??2: DuckDuckGo
    for method in ["ddgs", "duck_html"]:
        try:
            if method == "ddgs":
                from duckduckgo_search import DDGS
                with DDGS() as ddgs:
                    rs = list(ddgs.text(query, max_results=max_results))
                if rs:
                    return [{"title": r.get("title",""), "url": r.get("href",""), "body": r.get("body","")} for r in rs]
            elif method == "duck_html":
                hdrs = {"User-Agent": "Mozilla/5.0"}
                rp = requests.post("https://html.duckduckgo.com/html/", data={"q": query}, headers=hdrs, timeout=10)
                sp = BeautifulSoup(rp.text, "html.parser")
                rs = []
                for el in sp.select(".result"):
                    a = el.select_one(".result__title a")
                    sn = el.select_one(".result__snippet")
                    if a:
                        rs.append({"title": a.get_text(strip=True), "url": a.get("href",""), "body": sn.get_text(strip=True) if sn else ""})
                        if len(rs) >= max_results:
                            break
                if rs:
                    return rs
        except:
            continue
    return []


def read_url(url, max_chars=4000):
    """读取网页内容"""
    try:
        hdrs = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        rp = requests.get(url, headers=hdrs, timeout=10)
        rp.encoding = rp.apparent_encoding
        sp = BeautifulSoup(rp.text, "html.parser")
        for t in sp(["script","style","nav","footer","header","aside"]):
            t.decompose()
        txt = sp.get_text(separator="\n", strip=True)
        txt = "\n".join(l for l in txt.split("\n") if l.strip())
        return txt[:max_chars] + ("..." if len(txt) > max_chars else "")
    except:
        return ""


def research_topic(topic, depth="standard"):
    """调研流程：搜索+阅读+分析+报告"""
    print(f'\n{"="*50}\n开始调研: {topic}\n{"="*50}')

    print("\n[Step 1/3] 搜索资料...")
    results = search_web(topic, max_results=5 if depth=="standard" else 8)

    if not results:
        return {"topic": topic, "report": "未找到相关结果，请换个关键词或检查网络。", "sources": []}

    print("\n[Step 2/3] 阅读资料...")
    sources, all_content = [], []
    for i, r in enumerate(results, 1):
        print(f"  [{i}/{len(results)}] {r['title']}")
        content = read_url(r["url"])
        sources.append(r | {"content": content})
        all_content.append(f"来源{i}: {r['title']}\n{r['url']}\n\n{content}")

    print("\n[Step 3/3] AI生成报告...")
    llm = get_llm(temperature=0.3)
    src_text = "\n---\n".join(all_content)

    sys_prompt = "你是研究分析师。基于资料生成报告。包含：1.概述 2.核心发现 3.详细分析 4.趋势。用中文，勿编造。"
    if depth == "standard":
        sys_prompt = "你是研究助手。基于资料生成摘要。包含核心结论和主要发现。用中文。"

    prompt = ChatPromptTemplate.from_messages([
        ("system", sys_prompt),
        ("human", f"主题：{topic}\n\n资料：\n{src_text}"),
    ])

    response = (prompt | llm).invoke({})
    return {"topic": topic, "report": response.content, "sources": sources, "depth": depth}


def ask_followup(question, research_result):
    context = f"主题: {research_result['topic']}\n报告: {research_result['report']}"
    prompt = ChatPromptTemplate.from_messages([
        ("system", "基于调研资料回答追问。资料不足则如实告知。用中文。"),
        ("human", f"背景：{context}\n\n追问：{question}"),
    ])
    return (prompt | get_llm(temperature=0.3)).invoke({}).content


if __name__ == "__main__":
    t = input("调研主题: ")
    r = research_topic(t)
    print("\n" + r["report"])
