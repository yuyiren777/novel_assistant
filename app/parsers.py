from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from .schemas import CharacterRelation


def extract_json_object(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or start >= end:
        raise ValueError("The model did not return a valid JSON object.")

    return json.loads(cleaned[start : end + 1])


def parse_relations(text: str) -> tuple[str, List[CharacterRelation]]:
    payload = extract_json_object(text)
    answer = str(payload.get("answer", "")).strip()
    raw_relations = payload.get("relations", [])

    relations: List[CharacterRelation] = []
    if isinstance(raw_relations, list):
        for item in raw_relations:
            if not isinstance(item, dict):
                continue
            source = str(item.get("source", "")).strip()
            target = str(item.get("target", "")).strip()
            relation = str(item.get("relation", "")).strip()
            if source and target and relation:
                relations.append(
                    CharacterRelation(
                        source=source,
                        target=target,
                        relation=relation,
                        evidence=str(item.get("evidence", "")).strip(),
                    )
                )

    return answer, relations
