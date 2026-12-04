"""Deployment-time service bindings. Only the configured model receives CAD context."""

import math
import re
import time
import threading
from copy import deepcopy
from urllib.parse import urlsplit

import requests

from .chat_types import ProviderError, IncompleteResponse, ProviderTurn, TransientProviderError, parse_decision
from environment_codec import digest, wire_messages
from .compiler import GEOMETRY_M, Rejection, length, name
from .decision_contract import response_format


def response_usage(body):
    usage = body.get("usage") or {}
    fields = ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")
    measured = {key: usage[key] for key in fields if type(usage.get(key)) is int}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if type(cached) is int:
        measured["prompt_cache_hit_tokens"] = cached
    return measured


class ChatCompletions:
    def __init__(self, base_url, model, *, api_key=None, json_mode=False, max_tokens=4096, timeout=180,
                 thinking_control="server", structured=False):
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("https", "http") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("An explicit HTTP(S) model base URL is required")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("A deployment model id is required")
        self.url = base_url.rstrip("/")
        if not self.url.endswith("/chat/completions"):
            self.url += "/chat/completions"
        self.model, self.api_key, self.json_mode = model, api_key, json_mode
        self.max_tokens, self.timeout = max_tokens, timeout
        if thinking_control not in ("server", "vllm", "deepseek", "reasoning_effort"):
            raise ValueError("Unknown non-thinking control")
        self.thinking_control = thinking_control
        self.structured = structured
        self.format_level = 2

    def _complete(self, messages, encoding):
        messages = wire_messages(messages)
        data = {"model": self.model, "messages": messages, "max_tokens": min(self.max_tokens, 384) if encoding else self.max_tokens}
        if self.thinking_control == "vllm":
            data["chat_template_kwargs"] = {"enable_thinking": False}
        elif self.thinking_control == "deepseek":
            data["thinking"] = {"type":"disabled"}
        elif self.thinking_control == "reasoning_effort":
            data["reasoning_effort"] = "none"
        if self.structured and not encoding:
            if self.format_level == 2:
                data["response_format"] = response_format(messages)
            elif self.format_level == 1:
                data["response_format"] = {"type": "json_object"}
        elif not encoding and self.json_mode:
            data["response_format"] = {"type": "json_object"}
        headers = {"Authorization": "Bearer " + self.api_key} if self.api_key else {}
        receipt = {"wire_sha256": digest(messages), "model": self.model,
                   "purpose": "environment_encoding" if encoding else "decision"}
        start = time.monotonic()
        try:
            with requests.Session() as http:
                http.trust_env = False
                transient = 0
                while True:
                    receipt["http_attempts"] = receipt.get("http_attempts", 0) + 1
                    try:
                        result = http.post(self.url, json=data, headers=headers, timeout=(10, self.timeout), allow_redirects=False)
                    except (requests.ConnectionError, requests.Timeout):
                        if transient:
                            raise
                    else:
                        receipt["http_status"] = result.status_code
                        if result.status_code == 200:
                            body = result.json()
                            row = body["choices"][0]
                            usage = response_usage(body)
                            if (encoding and row.get("finish_reason") == "length"
                                    and data["max_tokens"] < self.max_tokens):
                                receipt["truncated_encoding"] = dict(usage, max_tokens=data["max_tokens"])
                                data["max_tokens"] = self.max_tokens
                                continue
                            break
                        fmt = data.get("response_format", {}).get("type")
                        if self.structured and fmt and result.status_code in (400, 422, 501) and any(
                            word in result.text[:3000].lower() for word in ("response_format", "json_schema", "json schema", "json_object", "grammar", "structured output")
                        ):
                            if fmt == "json_schema":
                                self.format_level = min(self.format_level, 1)
                                data["response_format"] = {"type":"json_object"}
                            else:
                                self.format_level = 0
                                data.pop("response_format")
                            continue
                        if result.status_code not in (408, 429, 500, 502, 503, 504):
                            hint = {400: "核对请求字段与上下文容量", 401: "检查 API 密钥", 403: "检查模型访问授权",
                                    404: "检查模型 ID 和接口路径", 413: "请求超过站点容量", 422: "检查非思考模式和请求格式"}.get(result.status_code, "检查模型服务")
                            raise ProviderError(f"Model HTTP {result.status_code} · {hint}", receipt=receipt)
                        if transient:
                            raise TransientProviderError(f"Model HTTP {result.status_code} · 已重试，请检查服务负载", receipt=receipt)
                    transient += 1
                    time.sleep(0.5)
                if data.get("response_format"):
                    receipt["response_format"] = data["response_format"]["type"]
            receipt.update(usage, provider_model=body.get("model"), max_tokens=data["max_tokens"])
            content = row["message"]["content"]
            if row.get("finish_reason") != "stop" or not isinstance(content, str) or not content.strip():
                reason = row.get("finish_reason")
                detail = reason if reason in ("length", "content_filter", "tool_calls") else "empty or unfinished"
                receipt["finish_reason"] = detail
                raise IncompleteResponse("Incomplete model response: " + detail, receipt=receipt)
            usage = body.get("usage") or {}
            reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            if (any(row["message"].get(k) for k in ("reasoning","reasoning_content","reasoning_details","analysis"))
                    or reasoning_tokens or re.search(r"</?(?:think|thinking|analysis)(?:\s|>)", content, re.I)):
                raise ProviderError("MODEL_REASONING_ENABLED: configure the endpoint for non-thinking responses", receipt=receipt)
            action = None if encoding else parse_decision(content)
            return ProviderTurn(action, content, receipt)
        except requests.RequestException as exc:
            raise ProviderError("Model transport: " + type(exc).__name__, receipt=receipt) from None
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            raise IncompleteResponse("Invalid chat completion: " + type(exc).__name__, receipt=receipt) from None
        finally:
            receipt["elapsed_s"] = time.monotonic() - start

    def encode_feedback(self, messages):
        return self._complete(messages, True)

    def generate_turn(self, task, messages):
        if task != "assist":
            raise ValueError("Unknown task")
        return self._complete(messages, False)


class SolverRegistry:
    """Register a site's trusted Python adapter at application startup, outside model tools."""

    def __init__(self):
        self._adapter = None
        self._info = {"status": "not_registered"}
        self._lock = threading.RLock()

    @staticmethod
    def _describe(info):
        if (not isinstance(info, dict) or info.get("protocol") != "cad-constraints/1"
                or info.get("units") != "m" or not isinstance(info.get("id"), str) or not info["id"].strip()):
            raise ValueError("Incompatible constraint adapter description")
        unavailable = info.get("status") == "unavailable"
        kinds = info.get("constraints")
        if (not isinstance(kinds, list) or not all(isinstance(k, str) and k for k in kinds)
                or (unavailable and (kinds or not isinstance(info.get("code"), str)))
                or (not unavailable and (not kinds or not isinstance(info.get("version"), str) or not info["version"].strip()))):
            raise ValueError("Invalid constraint capabilities")
        keys = ("id", "version", "protocol", "units", "constraints", "forms", "dimensions",
                "point_format", "bridge_protocol", "headers_sha256", "runtime_sha256", "code")
        return {"status": "unavailable" if unavailable else "registered",
                **{k: deepcopy(info[k]) for k in keys if k in info}}

    def register(self, adapter):
        with self._lock:
            if self._adapter is not None:
                raise ValueError("A solver is already registered")
            if not callable(getattr(adapter, "solve", None)):
                raise ValueError("Missing constraint solve interface")
            self._info = self._describe(adapter.describe())
            self._adapter = adapter

    def refresh(self):
        with self._lock:
            if self._adapter is not None:
                probe = getattr(self._adapter, "refresh", self._adapter.describe)
                self._info = self._describe(probe())
            return deepcopy(self._info)

    def describe(self):
        with self._lock:
            return deepcopy(self._info)

    def solve(self, unknowns, constraints, known):
        with self._lock:
            return self._solve(unknowns, constraints, known)

    def _solve(self, unknowns, constraints, known):
        if self._adapter is None:
            raise Rejection("SOLVER_NOT_REGISTERED")
        if self._info["status"] != "registered":
            raise Rejection(self._info["code"])
        if not isinstance(unknowns, list) or not unknowns or len(set(map(name, unknowns))) != len(unknowns):
            raise Rejection("INVALID_UNKNOWNS")
        if set(unknowns) & known.keys():
            raise Rejection("SYMBOL_ALREADY_BOUND")
        if not isinstance(constraints, list) or not constraints:
            raise Rejection("EMPTY_CONSTRAINT_GRAPH")
        if any(not isinstance(r, dict) or r.get("kind") not in self._info["constraints"] for r in constraints):
            raise Rejection("UNSUPPORTED_CONSTRAINT")
        try:
            answer = self._adapter.solve({"unknowns": list(unknowns), "constraints": deepcopy(constraints),
                                          "known_m": dict(known), "tolerance_m": GEOMETRY_M})
        except Rejection:
            raise
        except Exception as exc:
            raise Rejection("SOLVER_TRANSPORT", type(exc).__name__) from None
        if not isinstance(answer, dict) or answer.get("status") != "solved":
            raise Rejection("CONSTRAINTS_UNSOLVED", str(answer.get("status")) if isinstance(answer, dict) else "invalid_result")
        vals = answer.get("values_m")
        residual, dof = answer.get("max_residual_m"), answer.get("degrees_of_freedom")
        if (not isinstance(vals, dict) or set(vals) != set(unknowns)
            or type(dof) is not int or dof != 0
            or type(residual) not in (int, float) or not math.isfinite(residual) or not 0 <= residual <= GEOMETRY_M):
            raise Rejection("UNCERTIFIED_SOLUTION")
        return {"values_m": {k: length(v) for k, v in vals.items()}, "max_residual_m": residual,
                "degrees_of_freedom": dof, "solver": self.describe()}
