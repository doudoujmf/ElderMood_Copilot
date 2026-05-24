import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


class RunLogger:
    def __init__(self, log_dir: Path):
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.terminal_path = log_dir / f"terminal_{stamp}.log"
        self.debug_path = log_dir / f"debug_{stamp}.jsonl"

    def emit(self, message: str = "") -> None:
        print(message, flush=True)
        with self.terminal_path.open("a", encoding="utf-8") as f:
            f.write(message + "\n")

    def debug(self, event: str, data: Dict[str, Any]) -> None:
        row = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "event": event,
            "data": data,
        }
        with self.debug_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
