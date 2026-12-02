from pathlib import Path
import json
import os
import re
import requests


MODEL = "deepseek-flash"
FAMILY = "DeepSeek-V4.1-Flash"
API = "https://api.deepseek.com"
ROOT = Path(__file__).resolve().parent
EFFORT = {"assist": "low", "teacher": "max", "maintenance": "max"}


class ProviderError(RuntimeError):
    pass


class TransientProviderError(ProviderError):
    pass


class DeepSeek:
    def __init__(self, root=ROOT, session=None, *, completion_budget=None):
        self.root = root
        self.session = session or requests.Session()
        self.completion_budget = completion_budget

    def headers(self):
        key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not key:
            ref = self.root / ".cad" / "credentials.ref"
            path = os.getenv("DEEPSEEK_KEY_FILE") or (
                ref.read_text(encoding="utf-8-sig").strip() if ref.is_file() else ""
            )
            if path and Path(path).is_file():
                key = Path(path).read_text(encoding="utf-8-sig").strip()
        if not re.fullmatch(r"sk-[\w-]{16,}", key):
            raise ProviderError("Set DEEPSEEK_API_KEY or DEEPSEEK_KEY_FILE.")
        return {"Authorization": "Bearer " + key}

    def request(self, method, endpoint, **kwargs):
        try:
            response = self.session.request(
                method,
                API + endpoint,
                headers=self.headers(),
                timeout=(12, 420 if (self.completion_budget or 0) > 16384 else 180),
                allow_redirects=False,
                **kwargs,
            )
        except requests.RequestException as exc:
            raise TransientProviderError(
                f"DeepSeek transport error ({type(exc).__name__})."
            ) from None
        if response.status_code == 429 or 500 <= response.status_code < 600:
            raise TransientProviderError(f"DeepSeek HTTP {response.status_code}.")
        if response.status_code != 200:
            raise ProviderError(f"DeepSeek HTTP {response.status_code}.")
        return response.json()

    def verify(self):
        rows = self.request("GET", "/models").get("data", [])
        if not any(m.get("id") == MODEL and m.get("name") == FAMILY for m in rows):
            raise ProviderError(
                "This account does not map deepseek-flash to DeepSeek-V4.1-Flash."
            )
        return FAMILY

    def generate(self, task, instruction, payload):
        effort = EFFORT[task]
        self.verify()
        envelope = self.request(
            "POST",
            "/chat/completions",
            json={
                "model": MODEL,
                "thinking": {"type": "enabled"},
                "reasoning_effort": effort,
                "response_format": {"type": "json_object"},
                "max_tokens": self.completion_budget
                or (16384 if task == "maintenance" else 4096),
                "messages": [
                    {"role": "system", "content": instruction},
                    {
                        "role": "user",
                        "content": json.dumps(payload, ensure_ascii=False),
                    },
                ],
            },
        )
        if envelope.get("model") != MODEL:
            raise ProviderError("DeepSeek response model mismatch.")
        choices = envelope.get("choices", [])
        if not choices or choices[0].get("finish_reason") != "stop":
            reason = choices[0].get("finish_reason") if choices else "no_choices"
            raise ProviderError(
                f"DeepSeek did not finish the JSON response ({reason})."
            )
        obj = json.loads(choices[0]["message"]["content"])
        if not isinstance(obj, dict):
            raise ProviderError("Expected a JSON object.")
        return obj
