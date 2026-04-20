from typing import Any, Protocol


class TextGenerator(Protocol):
    model_id: str

    def generate(
        self,
        query: str,
        intent: str,
        retrieved_context: list[dict[str, Any]],
    ) -> str:
        ...
