import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

from config import PROJECT_DIR
from dashscope_client import DashScopeChat
from logger import RunLogger
from prompts import DECISION_PROMPT, FACE_PROMPT, FUSE_PROMPT, LOCATION_PROMPT
from utils import image_data_url


def default_elder_profile(elder_id: str) -> Dict[str, Any]:
    return {
        "elder_id": elder_id,
        "elder_name": "王奶奶",
        "baseline": {
            "usual_valence": 0.05,
            "usual_speech_energy": 0.55,
            "usual_social_exposure_level": "medium",
            "usual_mobility_level": "medium",
        },
        "preferences": {
            "favorite_topics": ["园艺", "老照片", "孙子"],
            "comfort_style": "温和怀旧",
        },
        "authorized_hours": [0, 23],
        "do_not_disturb_hours": [],
    }


class ElderMoodTools:
    def __init__(self, chat: DashScopeChat, logger: RunLogger):
        self.chat = chat
        self.logger = logger
        self.profile: Dict[str, Any] = {}

    def validate_inputs(
        self,
        elder_id: str,
        image_input: str,
        audio_input: Optional[str] = None,
        location_input: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        errors = []
        image_path = Path(image_input)
        if not elder_id.strip():
            errors.append("elder_id 不能为空")
        if not image_path.exists():
            errors.append(f"图片不存在: {image_input}")
        if audio_input and not Path(audio_input).exists():
            errors.append(f"音频不存在: {audio_input}")

        timestamp = timestamp or datetime.now().isoformat(timespec="seconds")
        try:
            dt = datetime.fromisoformat(timestamp)
        except ValueError:
            dt = datetime.now()
            errors.append("timestamp 非 ISO 格式，已使用当前时间继续 demo")

        self.profile = default_elder_profile(elder_id)
        start_hour, end_hour = self.profile["authorized_hours"]
        in_window = start_hour <= dt.hour <= end_hour
        if not in_window:
            errors.append("当前时间不在授权采集时间窗")

        return {
            "valid": not errors,
            "invalid_reason": errors,
            "elder_id": elder_id,
            "image_input": str(image_path),
            "audio_input": audio_input,
            "location_input": location_input or "未知地点",
            "timestamp": timestamp,
            "authorization": {"in_authorized_window": in_window, "do_not_disturb": False},
        }

    def analyze_face_emotion(self, image_input: str, elder_id: str) -> Dict[str, Any]:
        image_path = Path(image_input)
        return self.chat.json_completion(
            "tool.analyze_face_emotion",
            FACE_PROMPT,
            [
                {"type": "text", "text": f"elder_id={elder_id}。请分析图片中的可观察情绪线索，严格输出 JSON。"},
                {"type": "image_url", "image_url": {"url": image_data_url(image_path)}},
            ],
        )

    def analyze_voice_emotion(self, elder_id: str, audio_input: Optional[str] = None) -> Dict[str, Any]:
        if not audio_input:
            return {
                "dominant_voice_emotion": "unknown",
                "transcript": "",
                "speech_features": {
                    "speech_energy": None,
                    "speaking_rate": "unknown",
                    "pause_frequency": "unknown",
                    "pitch_variability": "unknown",
                    "voice_tremor_likelihood": None,
                    "crying_tone_likelihood": None,
                },
                "risk_flags": {
                    "low_energy": False,
                    "slow_speech": False,
                    "frequent_pauses": False,
                    "voice_tremor": False,
                    "distress_tone": False,
                    "negative_self_expression": False,
                    "acute_help_request": False,
                },
                "confidence": 0.0,
                "free_text_observation": "本次 demo 未提供音频输入，语音工具返回占位结果，不参与主要风险判断。",
            }
        return {
            "dominant_voice_emotion": "unknown",
            "transcript": "",
            "speech_features": {},
            "risk_flags": {},
            "confidence": 0.1,
            "free_text_observation": f"已收到音频路径 {audio_input}，当前最小版本未接入真实语音模型。",
        }

    def analyze_location_behavior(
        self,
        elder_id: str,
        image_input: str,
        timestamp: str,
        location_input: Optional[str] = None,
    ) -> Dict[str, Any]:
        user_text = (
            f"elder_id={elder_id}; timestamp={timestamp}; "
            f"location_input={location_input or '未知地点'}。"
            "如果图片不能可靠判断地点，请降低 confidence。"
        )
        return self.chat.json_completion(
            "tool.analyze_location_behavior",
            LOCATION_PROMPT,
            [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": image_data_url(Path(image_input))}},
            ],
        )

    def fuse_multimodal_signals(
        self,
        face_result: Dict[str, Any],
        voice_result: Dict[str, Any],
        location_result: Dict[str, Any],
        elder_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "face_result": face_result,
            "voice_result": voice_result,
            "location_result": location_result,
            "elder_profile": elder_profile or self.profile,
        }
        return self.chat.json_completion(
            "tool.fuse_multimodal_signals",
            FUSE_PROMPT,
            "以下是本次输入 JSON：\n" + json.dumps(payload, ensure_ascii=False, indent=2),
        )

    def save_mood_snapshot(self, elder_id: str, timestamp: str, fused_result: Dict[str, Any]) -> Dict[str, Any]:
        history_dir = PROJECT_DIR / "data"
        history_dir.mkdir(parents=True, exist_ok=True)
        path = history_dir / f"{elder_id}_mood_history.json"
        if path.exists():
            history = json.loads(path.read_text(encoding="utf-8"))
        else:
            history = []
            for i, score in enumerate([0.18, 0.24, 0.22, 0.29, 0.31]):
                history.append(
                    {
                        "snapshot_id": f"seed-{i + 1}",
                        "elder_id": elder_id,
                        "timestamp": (datetime.now() - timedelta(days=5 - i)).isoformat(timespec="seconds"),
                        "mood_state": "neutral",
                        "risk_score": score,
                        "risk_level_hint": "low" if score > 0.2 else "very_low",
                    }
                )
        snapshot = {
            "snapshot_id": str(uuid.uuid4()),
            "elder_id": elder_id,
            "timestamp": timestamp,
            **fused_result,
        }
        history.append(snapshot)
        path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"saved": True, "path": str(path), "snapshot": snapshot, "total_records": len(history)}

    def get_mood_history(self, elder_id: str, days: int = 14) -> Dict[str, Any]:
        path = PROJECT_DIR / "data" / f"{elder_id}_mood_history.json"
        if not path.exists():
            return {"elder_id": elder_id, "days": days, "records": []}
        records = json.loads(path.read_text(encoding="utf-8"))
        cutoff = datetime.now() - timedelta(days=days)
        filtered = []
        for item in records:
            try:
                if datetime.fromisoformat(item["timestamp"]) >= cutoff:
                    filtered.append(item)
            except Exception:
                filtered.append(item)
        return {"elder_id": elder_id, "days": days, "records": filtered}

    def decide_risk_level(
        self,
        current_snapshot: Dict[str, Any],
        mood_history: Dict[str, Any],
        elder_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "current_snapshot": current_snapshot,
            "mood_history": mood_history,
            "elder_profile": elder_profile or self.profile,
        }
        return self.chat.json_completion(
            "tool.decide_risk_level",
            DECISION_PROMPT,
            "以下是本次输入 JSON：\n" + json.dumps(payload, ensure_ascii=False, indent=2),
        )

    def execute_intervention(self, elder_id: str, decision: Dict[str, Any], fused_result: Dict[str, Any]) -> Dict[str, Any]:
        level = int(decision.get("risk_level", 0))
        actions = []
        if level == 0:
            actions.append({"type": "no_intervention", "content": "状态记录完成，本次不主动打扰。"})
        if level in (1, 2, 3):
            actions.append(
                {
                    "type": "comfort_content",
                    "content": "王奶奶，今天辛苦啦。要不要看看以前的老照片，或者聊聊您喜欢的园艺？我在这儿陪您慢慢说。",
                }
            )
        if level in (2, 3, 4):
            actions.append(
                {
                    "type": "notify_caregiver",
                    "content": f"请护工关注 {elder_id}：{decision.get('caregiver_suggestion', '建议主动问候并确认身体与情绪状态。')}",
                }
            )
        if level == 3:
            actions.append(
                {
                    "type": "notify_family",
                    "content": decision.get("family_suggestion", "建议家属今天电话或视频关心，语气保持温和陪伴。"),
                }
            )
        if level >= 4:
            actions.append({"type": "request_manual_check", "content": "请人工立即确认老人当前状态和安全情况。"})
        return {"executed": True, "actions": actions, "risk_level": level, "mood_state": fused_result.get("mood_state")}

    def render_daily_report(
        self,
        elder_id: str,
        fused_result: Dict[str, Any],
        decision: Dict[str, Any],
        intervention_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "elder_id": elder_id,
            "today_state": fused_result.get("mood_state_label", fused_result.get("mood_state")),
            "risk_score": fused_result.get("risk_score"),
            "risk_level": decision.get("risk_label"),
            "main_reasons": decision.get("reasons", []),
            "executed_actions": intervention_result.get("actions", []),
            "caregiver_suggestion": decision.get("caregiver_suggestion"),
            "family_suggestion": decision.get("family_suggestion"),
            "summary": fused_result.get("explanation"),
        }
