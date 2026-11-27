from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Word(BaseModel):
    text: str
    start: float
    end: float

    @model_validator(mode="after")
    def _ordered(self) -> "Word":
        if self.end < self.start:
            raise ValueError(f"word end < start: {self.text!r}")
        return self


class Sentence(BaseModel):
    index: int
    text: str
    start: float
    end: float
    first_word: int  # inclusive index into the word list
    last_word: int  # inclusive

    @property
    def duration(self) -> float:
        return self.end - self.start


class Candidate(BaseModel):
    first_sentence: int
    last_sentence: int
    start: float
    end: float
    score: float  # 0..100
    components: dict[str, float] = Field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start


class ClipSelection(BaseModel):
    """A clip chosen by Gemini or by the local scorer, expressed in sentence indices."""

    first_sentence: int
    last_sentence: int
    title: str
    reason: str
    score: float = 50.0
    source: Literal["gemini", "local"] = "local"


class RefinedClip(BaseModel):
    """A selection after boundary refinement: exact, word-safe source times."""

    selection: ClipSelection
    first_sentence: int
    last_sentence: int
    start: float
    end: float
    trimmed_sentences: list[int] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start
