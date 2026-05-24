import base64
import json
import os
from pathlib import Path


def api_key_for_model(model: str) -> str:
    env_name = f"DASHSCOPE_API_KEY_{model.replace('-', '_').upper()}"
    key = os.getenv(env_name) or os.getenv("DASHSCOPE_API_KEY")
    if not key:
        raise RuntimeError(f"请设置环境变量 {env_name} 或 DASHSCOPE_API_KEY")
    return key


def mask_key(key: str) -> str:
    return key[:8] + "****" if len(key) > 8 else "****"


def mime_type(path: Path) -> str:
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
    }.get(path.suffix.lower(), "image/jpeg")


def image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime_type(path)};base64,{encoded}"


def strip_json_markdown(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def compact_json(data) -> str:
    return json.dumps(data, ensure_ascii=False)
