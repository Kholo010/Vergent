"""Citation validation: every claim must cite context labels that exist."""

import re
from collections.abc import Collection
from typing import Any

from pydantic import BaseModel

from vergent.generation.schemas import CitedItem

_INLINE = re.compile(r"\s*\[([A-Z]\d+(?:\s*,\s*[A-Z]\d+)*)\]")


def _check_item(item: CitedItem, valid: Collection[str]) -> CitedItem:
    # Models sometimes put markers in the text ("... [S1, S3]"): move them to citations.
    inline = [label.strip() for group in _INLINE.findall(item.text) for label in group.split(",")]
    text = _INLINE.sub("", item.text).strip()
    cited = list(dict.fromkeys(label.strip().strip("[]") for label in [*item.citations, *inline]))
    kept = [c for c in cited if c in valid]
    dropped = [c for c in cited if c not in valid]
    return item.model_copy(
        update={
            "text": text,
            "citations": kept,
            "dropped_citations": dropped,
            "supported": bool(kept),
        }
    )


def _walk(value: Any, valid: Collection[str]) -> Any:
    if isinstance(value, CitedItem):
        return _check_item(value, valid)
    if isinstance(value, BaseModel):
        updates = {name: _walk(getattr(value, name), valid) for name in type(value).model_fields}
        return value.model_copy(update=updates)
    if isinstance(value, list):
        return [_walk(v, valid) for v in value]
    return value


def check_citations[T: BaseModel](output: T, valid_labels: Collection[str]) -> T:
    """Return a copy where unknown citations are removed and uncited items are unsupported."""
    return _walk(output, valid_labels)


def unsupported_items(output: BaseModel) -> list[CitedItem]:
    found: list[CitedItem] = []

    def visit(value: Any) -> None:
        if isinstance(value, CitedItem):
            if not value.supported:
                found.append(value)
        elif isinstance(value, BaseModel):
            for name in type(value).model_fields:
                visit(getattr(value, name))
        elif isinstance(value, list):
            for v in value:
                visit(v)

    visit(output)
    return found
