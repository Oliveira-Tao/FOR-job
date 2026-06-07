import os
from dotenv import load_dotenv

# 先加载 .env 文件
load_dotenv()

# ========== HuggingFace 镜像配置 ==========
# 国内用户请务必设置！解决无法下载模型的问题
hf_endpoint = os.getenv("HF_ENDPOINT", "https://hf-mirror.com").strip()
if hf_endpoint:
    os.environ["HF_ENDPOINT"] = hf_endpoint
    print(f"使用 HuggingFace 镜像: {hf_endpoint}")
else:
    print("使用 HuggingFace 官方源（国内可能无法访问）")

# 抑制 transformers 不必要的警告
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

# ========== LLM 配置 ==========
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

if not LLM_API_KEY:
    print("请配置 LLM_API_KEY (参考 .env.example)")
    print("推荐 DeepSeek: https://platform.deepseek.com/")

# ========== 路径配置 ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
