from dataclasses import dataclass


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
