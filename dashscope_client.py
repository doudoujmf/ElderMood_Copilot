import json
from typing import Any, Dict
from urllib import error, request

from config import BASE_URL, MODEL_NAME
from logger import RunLogger
from utils import strip_json_markdown


class DashScopeChat:
    def __init__(self, api_key: str, logger: RunLogger):
        self.api_key = api_key
        self.logger = logger

    def create(self, payload: Dict[str, Any], label: str) -> Dict[str, Any]:
        url = f"{BASE_URL}/chat/completions"
        safe_payload = json.loads(json.dumps(payload, ensure_ascii=False))
        self._redact_images(safe_payload)
        self.logger.emit(f"[API REQUEST] {label}: model={payload.get('model')} endpoint={url}")
        self.logger.debug("api_request", {"label": label, "payload": safe_payload})

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=120) as resp:
                raw = resp.read().decode("utf-8")
        except error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            self.logger.emit(f"[API ERROR] {label}: HTTP {exc.code} {raw[:800]}")
            self.logger.debug("api_error", {"label": label, "status": exc.code, "body": raw})
            raise
        except Exception as exc:
            self.logger.emit(f"[API ERROR] {label}: {type(exc).__name__}: {exc}")
            self.logger.debug("api_error", {"label": label, "error": repr(exc)})
            raise

        data = json.loads(raw)
        usage = data.get("usage", {})
        self.logger.emit(f"[API RESPONSE] {label}: usage={json.dumps(usage, ensure_ascii=False)}")
        self.logger.emit(f"[API RESPONSE BODY] {label}:")
        self.logger.emit(json.dumps(data, ensure_ascii=False, indent=2))
        self.logger.debug("api_response", {"label": label, "response": data})
        return data

    def json_completion(self, label: str, system: str, user_content: Any, temperature: float = 0.2) -> Dict[str, Any]:
        response = self.create(
            {
                "model": MODEL_NAME,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_content},
                ],
                "temperature": temperature,
                "max_tokens": 2048,
            },
            label,
        )
        content = response["choices"][0]["message"].get("content", "")
        return json.loads(strip_json_markdown(content))

    def _redact_images(self, value: Any) -> None:
        if isinstance(value, dict):
            for key, item in list(value.items()):
                if key == "url" and isinstance(item, str) and item.startswith("data:image/"):
                    value[key] = f"{item[:40]}...<base64 redacted, length={len(item)}>"
                else:
                    self._redact_images(item)
        elif isinstance(value, list):
            for item in value:
                self._redact_images(item)
