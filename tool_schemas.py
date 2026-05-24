TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "validate_inputs",
            "description": "校验老人 ID、图片/音频/地点输入和授权采集条件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "elder_id": {"type": "string"},
                    "image_input": {"type": "string"},
                    "audio_input": {"type": ["string", "null"]},
                    "location_input": {"type": ["string", "null"]},
                    "timestamp": {"type": "string"},
                },
                "required": ["elder_id", "image_input", "timestamp"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_face_emotion",
            "description": "调用 VLM 分析图片中的老人面部情绪线索。",
            "parameters": {
                "type": "object",
                "properties": {"image_input": {"type": "string"}, "elder_id": {"type": "string"}},
                "required": ["image_input", "elder_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_voice_emotion",
            "description": "分析语音情绪线索；无音频时返回占位结构化结果。",
            "parameters": {
                "type": "object",
                "properties": {"audio_input": {"type": ["string", "null"]}, "elder_id": {"type": "string"}},
                "required": ["elder_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_location_behavior",
            "description": "调用 VLM 结合图片和地点文本分析地点行为线索。",
            "parameters": {
                "type": "object",
                "properties": {
                    "elder_id": {"type": "string"},
                    "image_input": {"type": "string"},
                    "location_input": {"type": ["string", "null"]},
                    "timestamp": {"type": "string"},
                },
                "required": ["elder_id", "image_input", "timestamp"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fuse_multimodal_signals",
            "description": "融合图像、语音、地点结构化输出，生成综合情绪快照。",
            "parameters": {
                "type": "object",
                "properties": {
                    "face_result": {"type": "object"},
                    "voice_result": {"type": "object"},
                    "location_result": {"type": "object"},
                    "elder_profile": {"type": ["object", "null"]},
                },
                "required": ["face_result", "voice_result", "location_result"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_mood_snapshot",
            "description": "保存本次综合情绪快照到本地 data 目录。",
            "parameters": {
                "type": "object",
                "properties": {
                    "elder_id": {"type": "string"},
                    "timestamp": {"type": "string"},
                    "fused_result": {"type": "object"},
                },
                "required": ["elder_id", "timestamp", "fused_result"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_mood_history",
            "description": "读取老人最近若干天情绪历史。",
            "parameters": {
                "type": "object",
                "properties": {"elder_id": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["elder_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "decide_risk_level",
            "description": "结合当前快照和历史，判断 Level 0-4 干预等级。",
            "parameters": {
                "type": "object",
                "properties": {
                    "current_snapshot": {"type": "object"},
                    "mood_history": {"type": "object"},
                    "elder_profile": {"type": ["object", "null"]},
                },
                "required": ["current_snapshot", "mood_history"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_intervention",
            "description": "根据风险等级执行不打扰、陪伴、通知护工/家属或人工确认。",
            "parameters": {
                "type": "object",
                "properties": {
                    "elder_id": {"type": "string"},
                    "decision": {"type": "object"},
                    "fused_result": {"type": "object"},
                },
                "required": ["elder_id", "decision", "fused_result"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_daily_report",
            "description": "生成最终日报 JSON。",
            "parameters": {
                "type": "object",
                "properties": {
                    "elder_id": {"type": "string"},
                    "fused_result": {"type": "object"},
                    "decision": {"type": "object"},
                    "intervention_result": {"type": "object"},
                },
                "required": ["elder_id", "fused_result", "decision", "intervention_result"],
            },
        },
    },
]
