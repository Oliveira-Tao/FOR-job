import os
from dotenv import load_dotenv

load_dotenv()

# HuggingFace 镜像（国内用户）
hf_endpoint = os.getenv("HF_ENDPOINT", "https://hf-mirror.com").strip()
if hf_endpoint:
    os.environ["HF_ENDPOINT"] = hf_endpoint
    print(f"使用 HuggingFace 镜像: {hf_endpoint}")

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

# LLM 配置
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

if not LLM_API_KEY:
    print("请在 .env 中配置 LLM_API_KEY")

# 路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
