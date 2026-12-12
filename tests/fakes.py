"""In-memory fakes for the external services. Nothing here touches the network."""

import hashlib
import math
import re
from collections import defaultdict
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage

from atlasflow.schemas import LLMAnswer


def text_to_vector(text: str, dimensions: int) -> list[float]:
    """Deterministic bag-of-words hashing embedding: similar texts get similar vectors."""
    vector = [0.0] * dimensions
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % dimensions
        vector[bucket] += 1.0
    if not any(vector):
        vector[0] = 1.0
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector]


class FakeEmbeddings:
    def __init__(
        self,
        dimensions: int = 64,
        *,
        error: Exception | None = None,
        fail_on_batch: int | None = None,
        drop_one: bool = False,
        wrong_dimensions: bool = False,
        zero_vectors: bool = False,
    ) -> None:
        self.dimensions = dimensions
        self.error = error
        self.fail_on_batch = fail_on_batch
        self.drop_one = drop_one
        self.wrong_dimensions = wrong_dimensions
        self.zero_vectors = zero_vectors
        self.document_batches: list[list[str]] = []
        self.queries: list[str] = []

    def _vector(self, text: str) -> list[float]:
        if self.zero_vectors:
            return [0.0] * self.dimensions
        size = self.dimensions + 1 if self.wrong_dimensions else self.dimensions
        return text_to_vector(text, size)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches.append(list(texts))
        if self.error is not None or self.fail_on_batch == len(self.document_batches):
            raise self.error or RuntimeError("boom")
        vectors = [self._vector(t) for t in texts]
        return vectors[:-1] if self.drop_one else vectors

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        if self.error is not None:
            raise self.error
        return self._vector(text)

    @property
    def documents_embedded(self) -> int:
        return sum(len(b) for b in self.document_batches)


class FakeIndex:
    """Minimal in-memory Pinecone data-plane index with call recording and fault injection."""

    def __init__(self) -> None:
        self.data: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.faults: dict[str, list[tuple[int, Exception]]] = defaultdict(list)
        self.stats_lag_calls = 0  # describe_index_stats under-reports for this many calls
        self.page_size = 100

    # -- test helpers --
    def fail_on_call(self, method: str, call_number: int, error: Exception, *, times: int = 1) -> None:
        for offset in range(times):
            self.faults[method].append((call_number + offset, error))

    def count(self, method: str) -> int:
        return sum(1 for name, _ in self.calls if name == method)

    def namespace_ids(self, namespace: str) -> set[str]:
        return set(self.data[namespace])

    def _record(self, method: str, **kwargs: Any) -> None:
        self.calls.append((method, kwargs))
        number = self.count(method)
        for call_number, error in self.faults[method]:
            if call_number == number:
                raise error

    # -- Pinecone API subset --
    def upsert(self, vectors: list[dict[str, Any]], namespace: str | None = None, **kw: Any) -> Any:
        self._record("upsert", namespace=namespace, ids=[v["id"] for v in vectors], **kw)
        for v in vectors:
            self.data[namespace][v["id"]] = {"values": list(v["values"]), "metadata": dict(v["metadata"])}
        return SimpleNamespace(upserted_count=len(vectors))

    def list_paginated(
        self, namespace: str | None = None, limit: int | None = None, pagination_token: str | None = None, **kw: Any
    ) -> Any:
        self._record("list_paginated", namespace=namespace, **kw)
        ids = sorted(self.data[namespace])
        start = int(pagination_token or 0)
        page = ids[start : start + min(limit or self.page_size, self.page_size)]
        end = start + len(page)
        pagination = SimpleNamespace(next=str(end)) if end < len(ids) else None
        return SimpleNamespace(vectors=[SimpleNamespace(id=i) for i in page], pagination=pagination)

    def fetch(self, ids: list[str], namespace: str | None = None, **kw: Any) -> Any:
        self._record("fetch", namespace=namespace, ids=list(ids), **kw)
        found = {
            i: SimpleNamespace(values=self.data[namespace][i]["values"], metadata=self.data[namespace][i]["metadata"])
            for i in ids
            if i in self.data[namespace]
        }
        return SimpleNamespace(vectors=found)

    def delete(
        self,
        ids: list[str] | None = None,
        delete_all: bool | None = None,
        namespace: str | None = None,
        filter: dict | None = None,
        **kw: Any,
    ) -> dict:
        self._record("delete", namespace=namespace, ids=list(ids or []), delete_all=delete_all, filter=filter, **kw)
        for i in ids or []:
            self.data[namespace].pop(i, None)
        return {}

    def describe_index_stats(self, **kw: Any) -> Any:
        self._record("describe_index_stats", **kw)
        lag = self.stats_lag_calls > 0
        if lag:
            self.stats_lag_calls -= 1
        namespaces = {
            ns: SimpleNamespace(vector_count=max(len(vectors) - (1 if lag else 0), 0))
            for ns, vectors in self.data.items()
            if vectors
        }
        return SimpleNamespace(namespaces=namespaces)

    def query(
        self,
        vector: list[float],
        top_k: int,
        namespace: str | None = None,
        include_metadata: bool = False,
        include_values: bool = False,
        **kw: Any,
    ) -> Any:
        self._record("query", namespace=namespace, top_k=top_k, include_metadata=include_metadata, **kw)
        scored = []
        for vector_id, record in self.data[namespace].items():
            score = sum(a * b for a, b in zip(vector, record["values"], strict=True))
            scored.append((score, vector_id, record["metadata"]))
        scored.sort(key=lambda item: (-item[0], item[1]))
        matches = [
            SimpleNamespace(id=i, score=s, metadata=dict(m) if include_metadata else None)
            for s, i, m in scored[:top_k]
        ]
        return SimpleNamespace(matches=matches)


class FakePinecone:
    """Control-plane client returning a configurable index description."""

    def __init__(
        self,
        index: FakeIndex,
        *,
        dimension: int = 64,
        metric: str = "cosine",
        vector_type: str = "dense",
        ready: bool = True,
        host: str = "fake-index.svc.test.pinecone.io",
        error: Exception | None = None,
    ) -> None:
        self.index = index
        self.error = error
        self.description = SimpleNamespace(
            host=host,
            dimension=dimension,
            metric=metric,
            vector_type=vector_type,
            status=SimpleNamespace(ready=ready, state="Ready" if ready else "Initializing"),
        )
        self.describe_calls = 0

    def describe_index(self, name: str) -> Any:
        self.describe_calls += 1
        if self.error is not None:
            raise self.error
        return self.description

    def Index(self, name: str = "", host: str = "", **kwargs: Any) -> FakeIndex:  # noqa: N802 - SDK name
        return self.index


def structured_response(
    answer: LLMAnswer | None,
    *,
    parsing_error: Exception | None = None,
    finish_reason: str = "stop",
    usage: tuple[int, int] | None = (120, 40),
    refusal: str | None = None,
) -> dict[str, Any]:
    """What ``with_structured_output(..., include_raw=True).invoke`` returns (``usage=None``: unreported)."""
    raw = AIMessage(
        content="",
        response_metadata={"finish_reason": finish_reason},
        usage_metadata=(
            {"input_tokens": usage[0], "output_tokens": usage[1], "total_tokens": sum(usage)} if usage else None
        ),
        additional_kwargs={"refusal": refusal} if refusal else {},
    )
    return {"raw": raw, "parsed": answer, "parsing_error": parsing_error}


class FakeChatModel:
    """Stands in for ChatOpenAI; records the structured-output request and the messages."""

    def __init__(self, response: Any) -> None:
        self.response = response
        self.structured_output_calls: list[tuple[Any, dict[str, Any]]] = []
        self.invocations: list[list[Any]] = []

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "FakeChatModel":
        self.structured_output_calls.append((schema, kwargs))
        return self

    def invoke(self, messages: list[Any], config: Any = None) -> Any:
        self.invocations.append(messages)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class _ScriptedStructured:
    def __init__(self, model: "ScriptedChatModel", schema: Any, options: dict[str, Any]) -> None:
        self.model, self.schema, self.options = model, schema, options

    def invoke(self, messages: list[Any], config: Any = None) -> Any:
        name = self.schema.__name__
        self.model.calls.append((name, messages, self.options))
        self.model.configs.append(config)
        queue = self.model.queues.get(name, [])
        if not queue:
            raise AssertionError(f"unscripted {name} model call (the pipeline made an extra LLM call)")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class ScriptedChatModel:
    """Chat model with a queue of replies per structured schema; extra calls fail the test."""

    def __init__(
        self,
        *,
        assessments: list[Any] | None = None,
        answers: list[Any] | None = None,
        resolutions: list[Any] | None = None,
    ) -> None:
        self.queues: dict[str, list[Any]] = {
            "EvidenceAssessment": list(assessments or []),
            "LLMAnswer": list(answers or []),
            "ConversationResolution": list(resolutions or []),
        }
        self.calls: list[tuple[str, list[Any], dict[str, Any]]] = []
        self.configs: list[Any] = []

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _ScriptedStructured:
        return _ScriptedStructured(self, schema, kwargs)

    def calls_for(self, schema_name: str) -> list[tuple[str, list[Any], dict[str, Any]]]:
        return [call for call in self.calls if call[0] == schema_name]


def rerank_result(pairs: list[tuple[Any, Any]], *, units: int | None = 1) -> Any:
    """Shape of ``Pinecone.inference.rerank``'s result: ``.data`` items with index and score."""
    return SimpleNamespace(
        data=[SimpleNamespace(index=i, score=s) for i, s in pairs],
        usage=SimpleNamespace(rerank_units=units),
    )


class FakePineconeInference:
    """Stands in for ``Pinecone`` (only ``.inference.rerank``); records every call."""

    def __init__(self, reply: Any = None, *, error: Exception | None = None, delay_s: float = 0.0) -> None:
        self.reply, self.error, self.delay_s = reply, error, delay_s
        self.calls: list[dict[str, Any]] = []
        self.inference = SimpleNamespace(rerank=self._rerank)

    def _rerank(self, **kwargs: Any) -> Any:
        import time

        self.calls.append(kwargs)
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        reply = self.reply(kwargs) if callable(self.reply) else self.reply
        return reply


class RecordingLangSmithClient:
    """Stands in for ``langsmith.Client``: records runs and feedback, never touches the network.

    It subclasses the real client so ``RunTree`` and LangChain's tracer treat it like the real thing.
    """

    @staticmethod
    def create(**overrides: Any) -> Any:
        from langsmith import Client

        class _Recording(Client):
            def __init__(self) -> None:
                super().__init__(api_key="ls-test-FAKE-0123456789", auto_batch_tracing=False)
                self.created: list[dict[str, Any]] = []
                self.updated: list[dict[str, Any]] = []
                self.feedback: list[dict[str, Any]] = []
                self.fail_runs = overrides.get("fail_runs", False)
                self.fail_feedback = overrides.get("fail_feedback", False)
                self.project_id = "11111111-1111-1111-1111-111111111111"

            def create_run(self, name: str, inputs: Any, run_type: str, **kwargs: Any) -> None:
                if self.fail_runs:
                    raise RuntimeError("langsmith down")
                self.created.append({"name": name, "inputs": inputs, "run_type": run_type, **kwargs})

            def update_run(self, run_id: Any, **kwargs: Any) -> None:
                if self.fail_runs:
                    raise RuntimeError("langsmith down")
                self.updated.append({"run_id": str(run_id), **kwargs})

            def create_feedback(self, run_id: Any = None, key: str = "unnamed", **kwargs: Any) -> None:
                if self.fail_feedback:
                    raise RuntimeError("langsmith down")
                self.feedback.append({"run_id": str(run_id), "key": key, **kwargs})

            def read_project(self, **kwargs: Any) -> Any:
                return SimpleNamespace(id=self.project_id)

            def names(self) -> list[str]:
                return [run["name"] for run in self.created]

        return _Recording()
