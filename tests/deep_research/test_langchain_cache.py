from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration

from mast_retrieval.deep_research.langchain_cache import ArtifactLangChainCache


class MemoryStore:
    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}

    def read(self, key: str) -> bytes | None:
        return self.values.get(key)

    def write(self, key: str, payload: bytes) -> bool:
        self.values[key] = payload
        return True


def test_cache_round_trip_uses_hashed_identity_without_raw_prompt() -> None:
    store = MemoryStore()
    cache = ArtifactLangChainCache(store)  # type: ignore[arg-type]
    generations = [ChatGeneration(message=AIMessage(content="answer"))]

    cache.update("private question", "model settings", generations)
    result = cache.lookup("private question", "model settings")

    assert result is not None
    assert result[0].text == "answer"
    assert all("private question" not in key for key in store.values)


def test_malformed_cache_entry_is_a_miss() -> None:
    store = MemoryStore()
    cache = ArtifactLangChainCache(store)  # type: ignore[arg-type]
    key = cache._key("question", "model")
    store.values[key] = b"not json"
    assert cache.lookup("question", "model") is None
