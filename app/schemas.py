from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class BuildIndexRequest(BaseModel):
    file_path: str = Field(..., description="Novel txt file path")
    rebuild: bool = Field(False, description="Force rebuilding the vector database")


class BuildIndexResponse(BaseModel):
    message: str
    chunks: int
    db_path: str
    document_id: str = ""


class RelationGraphRequest(BaseModel):
    question: str = Field(..., description="Question to analyze")
    document_id: str = Field(..., description="Uploaded novel document id")
    file_path: Optional[str] = Field(None, description="Deprecated local txt path")
    top_k: int = Field(6, ge=1, le=64, description="Number of chunks to retrieve")
    rebuild: bool = Field(False, description="Force rebuilding the vector database")


class CharacterRelation(BaseModel):
    source: str
    target: str
    relation: str
    evidence: str = ""


class RelationGraphResponse(BaseModel):
    answer: str
    relations: List[CharacterRelation]
    contexts: List[str]
    image_url: str
