import os
import base64
import json
from pathlib import Path
from openai import OpenAI

# ==================== 配置区域 ====================

# 图片路径
IMAGE_PATH = "/Users/fangjinming/Documents/夏令营/中关村学院/黑客松/ElderMood_Copilot/picture_input/1.jpg"

# 模型选择（视觉模型）
MODEL_NAME = "qwen3-vl-flash"

# API Key 获取策略：优先使用带模型后缀的环境变量，否则使用默认的
API_KEY = os.getenv(f"DASHSCOPE_API_KEY_{MODEL_NAME.replace('-', '_').upper()}") or os.getenv("DASHSCOPE_API_KEY")
if not API_KEY:
    raise ValueError("请设置环境变量 DASHSCOPE_API_KEY 或 DASHSCOPE_API_KEY_QWEN_VL_MAX_LATEST")

# Base URL
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# ==================== 辅助函数 ====================

def encode_image_to_base64(image_path: str) -> str:
    """将图片转为 base64 字符串"""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"图片不存在: {image_path}")
    
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def get_image_mime_type(image_path: str) -> str:
    """根据后缀推断 MIME 类型"""
    ext = Path(image_path).suffix.lower()
    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }
    return mime_types.get(ext, "image/jpeg")

# ==================== 提示词 ====================

SYSTEM_PROMPT = """你是一位专业的老年情绪与心理状态分析专家。你的任务是分析图片中老人的面部表情和情绪状态。

【强制要求】
1. 你必须只输出纯 JSON，不要输出任何 markdown 代码块标记（如 ```json），不要添加任何解释性文字
2. 确保 JSON 格式合法，可以被 Python 的 json.loads() 直接解析
3. 所有数值必须在合理范围内（概率 0-1，分数合理）
4. 分析必须基于图片实际内容，不要虚构

【输出 JSON Schema】
{
  "dominant_emotion": "主要情绪（如 neutral, happiness, sadness, anger, fear, surprise, disgust, fatigue, anxiety）",
  "emotion_candidates": [
    {"emotion": "情绪标签", "score": 0.0到1.0的概率}
  ],
  "valence": 效价(-1.0到1.0，负到正),
  "arousal": 唤醒度(0.0到1.0，低到高),
  "facial_cues": {
    "smile_intensity": 微笑强度(0-1),
    "eye_openness": 眼睛睁开程度(0-1),
    "frown_likelihood": 皱眉可能性(0-1),
    "tearfulness_likelihood": 含泪可能性(0-1),
    "gaze_engagement": 眼神参与度(0-1),
    "facial_tension": 面部紧张度(0-1),
    "fatigue_likelihood": 疲劳可能性(0-1)
  },
  "risk_flags": {
    "low_mood": 情绪低落(boolean),
    "possible_anxiety": 可能焦虑(boolean),
    "fatigue": 疲劳(boolean),
    "possible_pain": 可能疼痛(boolean),
    "confusion": 困惑(boolean),
    "social_withdrawal": 社交退缩(boolean),
    "acute_distress": 急性痛苦(boolean)
  },
  "image_quality": {
    "face_visible": 面部是否可见(boolean),
    "lighting_quality": "good|poor|dark|overexposed",
    "occlusion_level": "none|partial|heavy",
    "image_blur": "low|medium|high"
  },
  "confidence": 整体置信度(0-1),
  "free_text_observation": "中文观察描述，简洁专业"
}

【分析要点】
- 重点关注老年人常见的情绪线索：疲劳、孤独、不适、疼痛、困惑
- 注意微表情：眉毛形态、嘴角方向、眼神聚焦度、眼睑状态
- 如果面部不清晰或图片质量差，如实反映并降低 confidence
"""

# ==================== 主逻辑 ====================

def analyze_emotion(image_path: str, api_key: str, model: str = "qwen-vl-max-latest"):
    """调用视觉模型分析图片情绪"""
    
    # 编码图片
    base64_image = encode_image_to_base64(image_path)
    mime_type = get_image_mime_type(image_path)
    
    # 初始化客户端
    client = OpenAI(
        api_key=api_key,
        base_url=BASE_URL,
    )
    
    # 构造消息
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "请分析这张图片中老人的情绪状态，严格按照上述 JSON Schema 输出结果。"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{base64_image}"
                    }
                }
            ]
        }
    ]
    
    # 调用 API
    print(f"正在调用模型: {model}")
    print(f"图片路径: {image_path}")
    print("-" * 50)
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,  # 低温度保证输出稳定
            max_tokens=2048,
        )
        
        # 获取原始输出
        raw_content = response.choices[0].message.content.strip()
        
        # 清理可能的 markdown 代码块
        if raw_content.startswith("```"):
            # 去掉开头的 ```json 或 ```
            lines = raw_content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            raw_content = "\n".join(lines).strip()
        
        # 解析 JSON
        result = json.loads(raw_content)
        
        # 格式化输出
        print("【API 调用成功】\n")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        
        return result
        
    except json.JSONDecodeError as e:
        print(f"【JSON 解析失败】模型返回了非标准 JSON 格式:")
        print(f"原始内容:\n{raw_content}")
        raise e
    except Exception as e:
        print(f"【调用失败】{type(e).__name__}: {e}")
        raise

# ==================== 运行 ====================

if __name__ == "__main__":
    # 打印环境变量信息（脱敏）
    masked_key = API_KEY[:8] + "****" if API_KEY and len(API_KEY) > 8 else "未设置"
    print(f"使用的 API Key: {masked_key}")
    print(f"Key 来源: {'带模型后缀的环境变量' if os.getenv(f'DASHSCOPE_API_KEY_{MODEL_NAME.replace('-', '_').upper()}') else '默认 DASHSCOPE_API_KEY'}")
    print()
    
    # 执行分析
    result = analyze_emotion(IMAGE_PATH, API_KEY, MODEL_NAME)
    
    # 可选：保存结果到文件
    output_path = Path(IMAGE_PATH).parent / f"{Path(IMAGE_PATH).stem}_emotion_result.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存至: {output_path}")