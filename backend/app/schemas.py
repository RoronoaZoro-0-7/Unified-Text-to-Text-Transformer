from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class TaskType(str, Enum):
    translation = "translation"
    summarization = "summarization"
    question_answering = "question_answering"


class PredictionRequest(BaseModel):
    task: TaskType
    text: str = Field(..., min_length=1, max_length=4000)
    context: str | None = Field(default=None, max_length=6000)
    max_new_tokens: int = Field(default=50, ge=8, le=128)
    temperature: float = Field(default=0.9, gt=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_context(self) -> "PredictionRequest":
        if self.task == TaskType.question_answering and not self.context:
            raise ValueError("context is required for question_answering")
        return self


class PredictionResponse(BaseModel):
    task: TaskType
    prompt: str
    output: str
    model_name: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
