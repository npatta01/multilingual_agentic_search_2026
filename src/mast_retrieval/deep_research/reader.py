"""Read complete corpus documents in an isolated selector/writer boundary."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from mast_retrieval.deep_research.config import ReaderConfig
from mast_retrieval.deep_research.contracts import (
    DocumentReadResult,
    DocumentReadStatus,
    ReadCoverage,
    ReaderExcerpt,
    ReaderFinding,
)

_CACHE_SCHEMA = "mast-deep-reader-v1"
_CHARS_PER_TOKEN = 4


class DocumentSource(Protocol):
    def get_document(self, document_id: str) -> Mapping[str, object] | None: ...


class ReaderProvider(Protocol):
    """The deliberately narrow provider surface used by this private tool."""

    def select_excerpts(self, *, question: str, source: str, prompt: str) -> object: ...

    def write_findings(
        self, *, groups: tuple[dict[str, object], ...], prompt: str
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class _Window:
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class _ResolvedGroup:
    group_id: str
    excerpts: tuple[ReaderExcerpt, ...]

    def payload(self) -> dict[str, object]:
        return {
            "group_id": self.group_id,
            "excerpts": [
                {
                    "text": excerpt.text,
                    "start_char": excerpt.start_char,
                    "end_char": excerpt.end_char,
                }
                for excerpt in self.excerpts
            ],
        }


class IsolatedDocumentReader:
    """Fetch a complete document, then expose only validated source findings.

    The selector receives the complete document (or deterministic overlapping
    windows) inside this class. The writer receives host-resolved exact
    excerpts only. Neither model response is returned to the caller.
    """

    def __init__(
        self,
        retrieval: DocumentSource,
        provider: ReaderProvider,
        config: ReaderConfig,
        *,
        select_prompt: str | Path = "",
        write_prompt: str | Path = "",
        prompt_loader: Any | None = None,
        cache: MutableMapping[str, DocumentReadResult] | None = None,
        max_windows: int | None = None,
    ) -> None:
        if max_windows is not None and max_windows <= 0:
            raise ValueError("max_windows must be positive")
        self.retrieval = retrieval
        self.provider = provider
        self.config = config
        self.select_prompt = self._resolve_prompt(
            select_prompt, prompt_loader, "select prompt"
        )
        self.write_prompt = self._resolve_prompt(
            write_prompt, prompt_loader, "write prompt"
        )
        self._cache = cache if cache is not None else {}
        self._max_windows = max_windows
        self._selector_semaphore = asyncio.Semaphore(config.max_parallel_reads)

    @staticmethod
    def _resolve_prompt(value: str | Path, loader: Any | None, name: str) -> str:
        if isinstance(value, Path):
            if loader is None:
                raise ValueError(f"{name} path requires prompt_loader")
            prompt = loader(value)
        else:
            prompt = value
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{name} must be non-empty")
        return prompt.strip()

    def read(self, document_id: str, focused_question: str) -> DocumentReadResult:
        """Synchronously run the isolated reader for one document."""

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.read_async(document_id, focused_question))
        raise RuntimeError("read() cannot run inside an event loop; use read_async()")

    async def read_async(
        self, document_id: str, focused_question: str
    ) -> DocumentReadResult:
        if not document_id.strip():
            raise ValueError("document ID must be non-empty")
        if not focused_question.strip():
            raise ValueError("focused question must be non-empty")

        try:
            raw_document = await asyncio.to_thread(
                self.retrieval.get_document, document_id
            )
        except Exception:
            return self._failed(document_id, "retrieval_failure")
        if raw_document is None:
            return self._failed(document_id, "document_not_found")

        source = raw_document.get("text")
        if not isinstance(source, str):
            return self._failed(document_id, "invalid_document")
        source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
        cache_key = self._cache_key(document_id, source_hash, focused_question)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return replace(cached, cache_hit=True, provider_calls=0)

        windows = self._windows(source)
        covered = tuple((window.start, window.end) for window in windows)
        partial = len(windows) < len(self._all_windows(source))
        selection_calls = len(windows)
        try:
            selections = await self._select_windows(
                document_id, focused_question, windows
            )
        except Exception:
            return self._failed(
                document_id,
                "selector_failure",
                provider_calls=max(1, selection_calls),
            )

        try:
            groups, rejected = self._resolve_groups(document_id, source, selections)
        except ValueError:
            return self._failed(
                document_id,
                "invalid_selector_output",
                provider_calls=selection_calls,
            )
        if not groups:
            invalid_selection = rejected > 0
            status: DocumentReadStatus = (
                "partial" if partial or invalid_selection else "no_relevant_evidence"
            )
            result = DocumentReadResult(
                document_id=document_id,
                status=status,
                coverage=ReadCoverage(
                    is_partial=partial or invalid_selection,
                    covered_ranges=covered,
                    reason=(
                        "reader_budget_exhausted"
                        if partial
                        else "invalid_selector_output"
                        if invalid_selection
                        else None
                    ),
                ),
                rejected_excerpt_count=rejected,
                provider_calls=selection_calls,
            )
            if not partial and not invalid_selection:
                self._cache[cache_key] = result
            return result

        try:
            raw_findings = await asyncio.to_thread(
                self.provider.write_findings,
                groups=tuple(group.payload() for group in groups),
                prompt=self.write_prompt,
            )
            findings = self._materialize_findings(raw_findings, groups)
        except Exception:
            return self._failed(
                document_id,
                "writer_failure",
                provider_calls=selection_calls + 1,
            )

        evidence_partial = partial or rejected > 0
        if not findings:
            status = "partial" if evidence_partial else "no_relevant_evidence"
        else:
            status = "partial" if evidence_partial else "complete"
        result = DocumentReadResult(
            document_id=document_id,
            status=status,
            findings=findings,
            coverage=ReadCoverage(
                is_partial=evidence_partial,
                covered_ranges=covered,
                reason=(
                    "reader_budget_exhausted"
                    if partial
                    else "invalid_selector_output"
                    if rejected > 0
                    else None
                ),
            ),
            rejected_excerpt_count=rejected,
            provider_calls=selection_calls + 1,
        )
        if not evidence_partial:
            self._cache[cache_key] = result
        return result

    def _failed(
        self, document_id: str, category: str, *, provider_calls: int = 0
    ) -> DocumentReadResult:
        return DocumentReadResult(
            document_id=document_id,
            status="failed",
            failure_category=category,
            failure_message="isolated document reader failed before a validated result",
            provider_calls=provider_calls,
        )

    def _cache_key(
        self, document_id: str, source_hash: str, focused_question: str
    ) -> str:
        provider_identity = {
            "class": (
                f"{type(self.provider).__module__}.{type(self.provider).__qualname__}"
            ),
            "model": getattr(self.provider, "model", None),
            "settings": getattr(self.provider, "model_settings", None),
            "revision": getattr(self.provider, "revision", None),
        }
        payload = {
            "schema": _CACHE_SCHEMA,
            "document_id": document_id,
            "source_sha256": source_hash,
            "focused_question": focused_question,
            "select_prompt_sha256": hashlib.sha256(
                self.select_prompt.encode("utf-8")
            ).hexdigest(),
            "write_prompt_sha256": hashlib.sha256(
                self.write_prompt.encode("utf-8")
            ).hexdigest(),
            "model_settings": provider_identity,
            "reader_settings": {
                "window_tokens": self.config.overflow_window_tokens,
                "overlap_tokens": self.config.overflow_window_overlap_tokens,
            },
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _all_windows(self, source: str) -> list[_Window]:
        max_chars = self.config.overflow_window_tokens * _CHARS_PER_TOKEN
        overlap_chars = self.config.overflow_window_overlap_tokens * _CHARS_PER_TOKEN
        if len(source) <= max_chars:
            return [_Window(0, len(source), source)]
        step = max_chars - overlap_chars
        windows: list[_Window] = []
        start = 0
        while start < len(source):
            end = min(start + max_chars, len(source))
            windows.append(_Window(start, end, source[start:end]))
            if end == len(source):
                break
            start += step
        return windows

    def _windows(self, source: str) -> list[_Window]:
        windows = self._all_windows(source)
        if self._max_windows is None:
            return windows
        return windows[: self._max_windows]

    async def _select_windows(
        self, document_id: str, question: str, windows: list[_Window]
    ) -> list[object]:
        async def select(window: _Window) -> object:
            async with self._selector_semaphore:
                return await asyncio.to_thread(
                    self.provider.select_excerpts,
                    question=question,
                    source=window.text,
                    prompt=self.select_prompt,
                )

        del document_id
        settled = await asyncio.gather(
            *(select(window) for window in windows),
            return_exceptions=True,
        )
        errors = [result for result in settled if isinstance(result, BaseException)]
        if errors:
            raise errors[0]
        return list(settled)

    def _resolve_groups(
        self, document_id: str, source: str, selections: list[object]
    ) -> tuple[tuple[_ResolvedGroup, ...], int]:
        del document_id
        groups: list[_ResolvedGroup] = []
        rejected = 0
        seen_text: set[str] = set()
        group_index = 0
        for selection in selections:
            for raw_group in self._groups_from_selection(selection):
                resolved: list[ReaderExcerpt] = []
                for raw_excerpt in self._excerpts_from_group(raw_group):
                    text = self._excerpt_text(raw_excerpt)
                    if text is None:
                        rejected += 1
                        continue
                    start = source.find(text)
                    if start < 0:
                        rejected += 1
                        continue
                    if text in seen_text:
                        continue
                    seen_text.add(text)
                    resolved.append(ReaderExcerpt(text, start, start + len(text)))
                if resolved:
                    group_index += 1
                    groups.append(
                        _ResolvedGroup(f"G{group_index:03d}", tuple(resolved))
                    )
        return tuple(groups), rejected

    @staticmethod
    def _groups_from_selection(selection: object) -> list[object]:
        if isinstance(selection, Mapping):
            if "groups" not in selection:
                raise ValueError("selector output has no groups")
            groups = selection["groups"]
        else:
            groups = getattr(selection, "groups", None)
        if not isinstance(groups, (list, tuple)):
            raise ValueError("selector groups must be a sequence")
        return list(groups)

    @staticmethod
    def _excerpts_from_group(group: object) -> list[object]:
        if isinstance(group, Mapping):
            if "excerpts" not in group:
                raise ValueError("selector group has no excerpts")
            excerpts = group["excerpts"]
        else:
            excerpts = getattr(group, "excerpts", None)
        if not isinstance(excerpts, (list, tuple)):
            raise ValueError("selector excerpts must be a sequence")
        return list(excerpts)

    @staticmethod
    def _excerpt_text(excerpt: object) -> str | None:
        if isinstance(excerpt, str):
            return excerpt if excerpt.strip() else None
        if isinstance(excerpt, Mapping):
            text = excerpt.get("text")
        else:
            text = getattr(excerpt, "text", None)
        return text if isinstance(text, str) and text.strip() else None

    @staticmethod
    def _materialize_findings(
        output: object, groups: tuple[_ResolvedGroup, ...]
    ) -> tuple[ReaderFinding, ...]:
        if isinstance(output, Mapping):
            if "findings" not in output:
                raise ValueError("writer output has no findings")
            raw_findings = output["findings"]
        else:
            raw_findings = getattr(output, "findings", None)
        if not isinstance(raw_findings, (list, tuple)):
            raise ValueError("writer findings must be a sequence")
        by_id = {group.group_id: group for group in groups}
        findings: list[ReaderFinding] = []
        for raw_finding in raw_findings:
            if isinstance(raw_finding, Mapping):
                statement = raw_finding.get("statement")
                group_id = raw_finding.get("evidence_group_id")
                uncertainty = raw_finding.get("uncertainty")
            else:
                statement = getattr(raw_finding, "statement", None)
                group_id = getattr(raw_finding, "evidence_group_id", None)
                uncertainty = getattr(raw_finding, "uncertainty", None)
            group = by_id.get(group_id) if isinstance(group_id, str) else None
            if not isinstance(statement, str) or not statement.strip():
                raise ValueError("writer finding statement must be non-empty")
            if group is None:
                raise ValueError("writer finding cites an unknown evidence group")
            if uncertainty is not None and not isinstance(uncertainty, str):
                raise ValueError("writer finding uncertainty must be text")
            findings.append(
                ReaderFinding(
                    statement=statement.strip(),
                    excerpts=group.excerpts,
                    uncertainty=uncertainty.strip() if uncertainty else None,
                )
            )
        return tuple(findings)


__all__ = [
    "DocumentSource",
    "IsolatedDocumentReader",
    "ReaderProvider",
]
