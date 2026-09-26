import time
from dataclasses import dataclass
from threading import Lock

from mast_retrieval.deep_research.config import ReaderConfig
from mast_retrieval.deep_research.reader import IsolatedDocumentReader

FULL_DOCUMENT = (
    "The catalog appeared in 1847. It was printed in York and revised in 1851."
)


def reader_config(*, window_tokens: int = 48, overlap_tokens: int = 4) -> ReaderConfig:
    return ReaderConfig(
        max_parallel_reads=4,
        overflow_window_tokens=window_tokens,
        overflow_window_overlap_tokens=overlap_tokens,
    )


@dataclass
class FakeRetrieval:
    documents: dict[str, str]

    def get_document(self, document_id: str) -> dict[str, object] | None:
        text = self.documents.get(document_id)
        return None if text is None else {"docid": document_id, "text": text}


class FakeProvider:
    def __init__(self, *, statement: str = "The catalog appeared in 1847.") -> None:
        self.statement = statement
        self.select_calls: list[str] = []
        self.write_calls: list[tuple[dict[str, object], ...]] = []
        self.invalid_excerpt = False
        self.duplicate_excerpt = False

    def select_excerpts(
        self, *, question: str, source: str, prompt: str
    ) -> dict[str, object]:
        del question, prompt
        self.select_calls.append(source)
        excerpts: list[dict[str, str]] = []
        if self.invalid_excerpt:
            excerpts.append({"text": "not in the source"})
        if "1847" in source:
            excerpts.append({"text": "The catalog appeared in 1847."})
            if self.duplicate_excerpt:
                excerpts.append({"text": "The catalog appeared in 1847."})
        if "1851" in source:
            excerpts.append({"text": "It was printed in York and revised in 1851."})
        if "date" in source and not excerpts:
            excerpts.append({"text": source[: min(20, len(source))]})
        return {"groups": [{"excerpts": excerpts}]} if excerpts else {"groups": []}

    def write_findings(
        self, *, groups: tuple[dict[str, object], ...], prompt: str
    ) -> dict[str, object]:
        del prompt
        self.write_calls.append(groups)
        findings = [
            {"statement": self.statement, "evidence_group_id": group["group_id"]}
            for group in groups
        ]
        return {"findings": findings}


def make_reader(
    documents: dict[str, str],
    provider: FakeProvider,
    *,
    config: ReaderConfig | None = None,
    max_windows: int | None = None,
) -> IsolatedDocumentReader:
    return IsolatedDocumentReader(
        FakeRetrieval(documents),
        provider,
        config or reader_config(),
        select_prompt="select exact excerpts",
        write_prompt="write source-close findings",
        max_windows=max_windows,
    )


def test_read_returns_source_close_findings_without_raw_document() -> None:
    provider = FakeProvider()
    reader = make_reader({"doc-7": FULL_DOCUMENT}, provider)

    result = reader.read("doc-7", "Which year was the catalog published?")

    assert result.status == "complete"
    assert result.findings[0].statement == "The catalog appeared in 1847."
    assert result.findings[0].excerpts[0].text in FULL_DOCUMENT
    assert FULL_DOCUMENT not in repr(result.model_visible_payload())
    assert FULL_DOCUMENT in provider.select_calls[0]
    assert FULL_DOCUMENT not in repr(provider.write_calls[0])


def test_selector_failure_settles_all_started_window_calls() -> None:
    class SettlingProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__()
            self.lock = Lock()
            self.started = 0
            self.finished = 0

        def select_excerpts(
            self, *, question: str, source: str, prompt: str
        ) -> dict[str, object]:
            del question, source, prompt
            with self.lock:
                self.started += 1
                call_number = self.started
            try:
                if call_number == 1:
                    raise RuntimeError("selector failed")
                time.sleep(0.02)
                return {"groups": []}
            finally:
                with self.lock:
                    self.finished += 1

    provider = SettlingProvider()
    reader = make_reader(
        {"doc-7": "x" * 200},
        provider,
        config=reader_config(window_tokens=8, overlap_tokens=1),
        max_windows=4,
    )

    result = reader.read("doc-7", "Find the fact")

    assert result.status == "failed"
    assert result.provider_calls == 4
    assert provider.started == provider.finished == 4


def test_invalid_exact_excerpt_is_discarded_without_losing_valid_sibling() -> None:
    provider = FakeProvider()
    provider.invalid_excerpt = True
    reader = make_reader({"doc-7": FULL_DOCUMENT}, provider)

    result = reader.read("doc-7", "Which year was the catalog published?")

    assert result.status == "partial"
    assert result.findings
    assert result.findings[0].excerpts[0].text == "The catalog appeared in 1847."
    assert result.rejected_excerpt_count == 1
    assert result.coverage.reason == "invalid_selector_output"


def test_duplicate_valid_excerpt_is_deduplicated_and_cacheable() -> None:
    provider = FakeProvider()
    provider.duplicate_excerpt = True
    reader = make_reader({"doc-7": FULL_DOCUMENT}, provider)

    first = reader.read("doc-7", "Which year was the catalog published?")
    second = reader.read("doc-7", "Which year was the catalog published?")

    assert first.status == "complete"
    assert first.rejected_excerpt_count == 0
    assert [
        excerpt.text for excerpt in first.findings[0].excerpts
    ].count("The catalog appeared in 1847.") == 1
    assert second.cache_hit is True


def test_all_invalid_excerpts_report_partial_instead_of_no_evidence() -> None:
    provider = FakeProvider()
    provider.invalid_excerpt = True
    reader = make_reader({"doc-7": "No dated evidence appears here."}, provider)

    result = reader.read("doc-7", "Find a publication date")

    assert result.status == "partial"
    assert result.coverage.is_partial is True
    assert result.coverage.reason == "invalid_selector_output"


def test_large_document_covers_every_window_or_reports_partial() -> None:
    document = " ".join(
        f"Sentence {index} gives date 18{index:02d}." for index in range(20)
    )
    provider = FakeProvider()
    reader = make_reader(
        {"large-doc": document},
        provider,
        config=reader_config(window_tokens=12, overlap_tokens=2),
    )

    result = reader.read("large-doc", "Find all relevant dates")

    assert result.status == "complete" or result.coverage.is_partial
    assert result.coverage.covered_ranges
    if result.coverage.is_partial:
        assert result.coverage.reason == "reader_budget_exhausted"
    else:
        assert result.coverage.covered_ranges[-1][1] == len(document)
    assert all(document not in repr(group) for group in provider.write_calls[0])


def test_large_document_reports_partial_coverage_when_window_budget_is_exhausted() -> (
    None
):
    document = " ".join(
        f"Sentence {index} gives date 18{index:02d}." for index in range(20)
    )
    provider = FakeProvider()
    reader = make_reader(
        {"large-doc": document},
        provider,
        config=reader_config(window_tokens=12, overlap_tokens=2),
        max_windows=1,
    )

    result = reader.read("large-doc", "Find all relevant dates")

    assert result.status == "partial"
    assert result.coverage.is_partial is True
    assert result.coverage.reason == "reader_budget_exhausted"
    assert result.coverage.covered_ranges


def test_cached_complete_result_makes_zero_provider_calls_on_replay() -> None:
    provider = FakeProvider()
    reader = make_reader({"doc-7": FULL_DOCUMENT}, provider)

    first = reader.read("doc-7", "Which year was the catalog published?")
    select_calls = len(provider.select_calls)
    write_calls = len(provider.write_calls)
    second = reader.read("doc-7", "Which year was the catalog published?")

    assert first.model_visible_payload() == second.model_visible_payload()
    assert len(provider.select_calls) == select_calls
    assert len(provider.write_calls) == write_calls
    assert second.cache_hit is True


def test_unknown_document_returns_typed_failure_without_provider_calls() -> None:
    provider = FakeProvider()
    reader = make_reader({}, provider)

    result = reader.read("missing", "Find evidence")

    assert result.status == "failed"
    assert result.failure_category == "document_not_found"
    assert provider.select_calls == []


def test_no_relevant_evidence_is_distinct_from_failure() -> None:
    provider = FakeProvider()
    reader = make_reader({"doc-7": "This text is unrelated."}, provider)

    result = reader.read("doc-7", "Which year was the catalog published?")

    assert result.status == "no_relevant_evidence"
    assert result.findings == ()
    assert result.failure_category is None
