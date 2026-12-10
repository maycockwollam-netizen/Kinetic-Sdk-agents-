"""Evaluation datasets (PR #187): validated, versioned, JSON/JSONL."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from kinetic_sdk.llm.evaluation.models import EvalCase


class EvaluationDatasetError(ValueError):
    """Invalid dataset / case."""


@dataclass(frozen=True)
class EvaluationDataset:
    """An ordered, deterministic collection of :class:`EvalCase`."""

    cases: Sequence[EvalCase]
    version: int = 1
    name: str = "dataset"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        seen: set[str] = set()
        for case in self.cases:
            if not isinstance(case, EvalCase):
                raise EvaluationDatasetError(f"non-EvalCase entry: {case!r}")
            if not case.case_id:
                raise EvaluationDatasetError("case_id must be non-empty")
            if case.case_id in seen:
                raise EvaluationDatasetError(f"duplicate case_id {case.case_id!r}")
            seen.add(case.case_id)
        if not isinstance(self.version, int) or self.version < 1:
            raise EvaluationDatasetError("dataset version must be a positive int")

    # --- ordering + access ------------------------------------------------

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[EvalCase]:
        return iter(self.cases)

    @property
    def case_ids(self) -> list[str]:
        return [case.case_id for case in self.cases]  # stable order

    def case(self, case_id: str) -> EvalCase:
        for case in self.cases:
            if case.case_id == case_id:
                return case
        raise EvaluationDatasetError(f"unknown case {case_id!r}")

    # --- serialization -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "metadata": dict(self.metadata),
            "cases": [case.to_dict() for case in self.cases],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(case.to_dict(), sort_keys=True) for case in self.cases) + "\n"

    # --- loading -----------------------------------------------------------

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, dataset_version: int | None = None) -> "EvaluationDataset":
        try:
            cases = [_case_from_dict(c) for c in data["cases"]]
        except (KeyError, TypeError) as exc:
            raise EvaluationDatasetError(f"dataset missing 'cases': {exc}") from exc
        return cls(
            cases=cases,
            version=dataset_version if dataset_version is not None else int(data.get("version", 1)),
            name=str(data.get("name", "dataset")),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, text: str, *, dataset_version: int | None = None) -> "EvaluationDataset":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise EvaluationDatasetError(f"invalid JSON dataset: {exc}") from exc
        return cls.from_dict(data, dataset_version=dataset_version)

    @classmethod
    def from_jsonl(cls, text: str, *, version: int = 1) -> "EvaluationDataset":
        cases: list[EvalCase] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(_case_from_dict(json.loads(line)))
            except json.JSONDecodeError as exc:
                raise EvaluationDatasetError(f"invalid JSONL line: {exc}") from exc
        return cls(cases=cases, version=version)

    @classmethod
    def load(cls, path: str | Path) -> "EvaluationDataset":
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".jsonl":
            return cls.from_jsonl(text)
        return cls.from_json(text)


def _case_from_dict(data: Mapping[str, Any]) -> EvalCase:
    return EvalCase(
        case_id=str(data.get("case_id", "")),
        input=str(data.get("input", "")),
        expected=data.get("expected"),
        required_properties=tuple(data.get("required_properties", ())),
        tags=frozenset(data.get("tags", ())),
        metadata=dict(data.get("metadata", {})),
    )