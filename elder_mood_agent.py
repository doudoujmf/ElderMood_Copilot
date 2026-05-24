import argparse
import json
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

from config import DEFAULT_IMAGE, MODEL_NAME, PROJECT_DIR
from dashscope_client import DashScopeChat
from logger import RunLogger
from prompts import AGENT_SYSTEM_PROMPT
from tool_schemas import TOOLS_SCHEMA
from tools import ElderMoodTools
from utils import api_key_for_model, mask_key


class FunctionCallingAgent:
    def __init__(self, chat: DashScopeChat, tools: ElderMoodTools, logger: RunLogger):
        self.chat = chat
        self.tools = tools
        self.logger = logger

    def run(
        self,
        elder_id: str,
        image_input: str,
        audio_input: Optional[str],
        location_input: Optional[str],
        timestamp: str,
    ) -> Dict[str, Any]:
        user_payload = {
            "elder_id": elder_id,
            "image_input": image_input,
            "audio_input": audio_input,
            "location_input": location_input,
            "timestamp": timestamp,
            "task": "请完成银龄情绪副驾 function calling demo，并生成可 debug 的最终报告。",
        }
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        final_report: Dict[str, Any] = {}

        for turn in range(16):
            response = self.chat.create(
                {
                    "model": MODEL_NAME,
                    "messages": messages,
                    "tools": TOOLS_SCHEMA,
                    "tool_choice": "auto",
                    "temperature": 0.1,
                    "max_tokens": 2048,
                },
                f"agent.turn_{turn + 1}",
            )
            message = response["choices"][0]["message"]
            messages.append(message)

            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                self.logger.emit("[AGENT FINAL TEXT]")
                self.logger.emit(message.get("content", ""))
                break

            for tool_call in tool_calls:
                name = tool_call["function"]["name"]
                args = json.loads(tool_call["function"].get("arguments") or "{}")
                self.logger.emit(f"[FUNCTION CALL] {name}({json.dumps(args, ensure_ascii=False)})")
                result = self._call_tool(name, args)
                self.logger.emit(f"[TOOL RESULT] {name}:")
                self.logger.emit(json.dumps(result, ensure_ascii=False, indent=2))
                self.logger.debug("tool_result", {"name": name, "result": result})

                if name == "render_daily_report":
                    final_report = result

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "name": name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        if not final_report:
            self.logger.emit("[WARN] 主 Agent 未主动产出最终报告，开始使用同一套工具执行兜底编排。")
            final_report = self.run_deterministic(elder_id, image_input, audio_input, location_input, timestamp)
        return final_report

    def run_deterministic(
        self,
        elder_id: str,
        image_input: str,
        audio_input: Optional[str],
        location_input: Optional[str],
        timestamp: str,
    ) -> Dict[str, Any]:
        validation = self.tools.validate_inputs(elder_id, image_input, audio_input, location_input, timestamp)
        if not validation["valid"]:
            return {"elder_id": elder_id, "error": validation["invalid_reason"]}
        face = self.tools.analyze_face_emotion(image_input, elder_id)
        voice = self.tools.analyze_voice_emotion(elder_id, audio_input)
        location = self.tools.analyze_location_behavior(elder_id, image_input, timestamp, location_input)
        fused = self.tools.fuse_multimodal_signals(face, voice, location, self.tools.profile)
        saved = self.tools.save_mood_snapshot(elder_id, timestamp, fused)
        history = self.tools.get_mood_history(elder_id, 14)
        decision = self.tools.decide_risk_level(saved["snapshot"], history, self.tools.profile)
        intervention = self.tools.execute_intervention(elder_id, decision, fused)
        return self.tools.render_daily_report(elder_id, fused, decision, intervention)

    def _call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        fn = getattr(self.tools, name)
        return fn(**args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ElderMood Copilot function-calling agent demo")
    parser.add_argument("--elder-id", default="E1024")
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument("--audio", default=None)
    parser.add_argument("--location", default="房间")
    parser.add_argument("--timestamp", default=datetime.now().isoformat(timespec="seconds"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = RunLogger(PROJECT_DIR / "log")
    try:
        api_key = api_key_for_model(MODEL_NAME)
        logger.emit("=== ElderMood Copilot Function Calling Demo ===")
        logger.emit(f"model: {MODEL_NAME}")
        logger.emit(f"api_key: {mask_key(api_key)}")
        logger.emit(f"image: {args.image}")
        logger.emit(f"location: {args.location}")
        logger.emit(f"timestamp: {args.timestamp}")
        logger.emit(f"terminal_log: {logger.terminal_path}")
        logger.emit(f"debug_jsonl: {logger.debug_path}")
        logger.emit("")

        chat = DashScopeChat(api_key, logger)
        tools = ElderMoodTools(chat, logger)
        agent = FunctionCallingAgent(chat, tools, logger)
        report = agent.run(args.elder_id, args.image, args.audio, args.location, args.timestamp)

        report_path = PROJECT_DIR / "log" / f"final_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        logger.emit("")
        logger.emit("=== FINAL REPORT ===")
        logger.emit(json.dumps(report, ensure_ascii=False, indent=2))
        logger.emit(f"final_report_path: {report_path}")
        logger.emit(f"terminal_output_saved_to: {logger.terminal_path}")
        return 0
    except Exception as exc:
        logger.emit("")
        logger.emit(f"[FATAL] {type(exc).__name__}: {exc}")
        logger.debug("fatal", {"error": repr(exc)})
        logger.emit(f"terminal_output_saved_to: {logger.terminal_path}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
