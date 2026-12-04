import json
import re
from dataclasses import dataclass


def parse_decision(content):
    block = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", content.strip(), re.I)
    result = json.loads(block.group(1) if block else content)
    if not isinstance(result, dict):
        raise ValueError("expected JSON object")
    return result


@dataclass(frozen=True)
class ProviderTurn:
    action: dict | None
    content: str
    receipt: dict


class ProviderError(RuntimeError):
    def __init__(self, message, *, receipt=None):
        super().__init__(message)
        self.receipt = receipt


class IncompleteResponse(ProviderError):
    pass


class TransientProviderError(ProviderError):
    pass
