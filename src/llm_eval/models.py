"""Typed records shared by every part of the platform."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Category = Literal["reasoning", "coding", "extraction", "summarization", "robustness"]
CATEGORIES: tuple[Category, ...] = (
    "reasoning", "coding", "extraction", "summarization", "robustness",
)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- What a correct answer looks like -------------------------------------------------


class AnswerCheck(Strict):
    """A single short answer, given on a final `ANSWER:` line."""

    type: Literal["answer"] = "answer"
    expected: str
    aliases: list[str] = []


class CodeCheck(Strict):
    """A Python function, run against (args, expected) pairs."""

    type: Literal["code"] = "code"
    entry_point: str
    tests: list[tuple[list[Any], Any]] = Field(min_length=1)
    solution: str


class JsonCheck(Strict):
    """A JSON object that must validate against a named schema and match field by field."""

    type: Literal["json"] = "json"
    schema_name: str
    expected: dict[str, Any]
    aliases: dict[str, list[Any]] = {}  # other values that are just as right, per field


class SummaryCheck(Strict):
    """Key facts to keep. Each fact lists interchangeable phrasings."""

    type: Literal["summary"] = "summary"
    facts: list[list[str]] = Field(min_length=1)
    max_words: int = 60
    reference: str


class TextCheck(Strict):
    """Phrases that must or must not appear. Each `include` group needs one hit."""

    type: Literal["text"] = "text"
    include: list[list[str]] = []
    exclude: list[str] = []
    max_words: int | None = None
    reference: str


Check = Annotated[
    AnswerCheck | CodeCheck | JsonCheck | SummaryCheck | TextCheck,
    Field(discriminator="type"),
]


class Case(Strict):
    id: str
    category: Category
    subcategory: str
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    input: str
    system: str | None = None
    check: Check
    perturb: bool = False
    # Filled in on generated variants only.
    base_id: str | None = None
    perturbation: str | None = None

    @model_validator(mode="after")
    def _variant_fields_go_together(self) -> Case:
        if (self.base_id is None) != (self.perturbation is None):
            raise ValueError("base_id and perturbation must be set together")
        return self


# --- Configuration --------------------------------------------------------------------


class GenerationOptions(Strict):
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 4096
    num_predict: int = 512


class BenchmarkConfig(Strict):
    models: list[str] = Field(min_length=1)
    dataset_dir: str = "datasets"
    prompt_version: str = "v1"
    categories: list[Category] = list(CATEGORIES)
    perturbations: bool = True
    repeats: int = Field(default=1, ge=1, le=10)
    limit: int | None = Field(default=None, ge=1)
    structured_output: bool = False
    timeout_s: float = Field(default=180, gt=0)
    options: GenerationOptions = GenerationOptions()

    @model_validator(mode="after")
    def _no_duplicate_models(self) -> BenchmarkConfig:
        if len(set(self.models)) != len(self.models):
            raise ValueError("models contains duplicates")
        return self


# --- Results --------------------------------------------------------------------------


class Timing(Strict):
    """Speed of one generation. Model load time is kept apart from everything else."""

    ttft_s: float | None = None
    total_s: float
    load_s: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    tokens_per_s: float | None = None


class Generation(Strict):
    text: str
    timing: Timing
    truncated: bool = False


class Score(Strict):
    passed: bool
    score: float = Field(ge=0, le=1)
    format_ok: bool
    schema_valid: bool | None = None  # None when the task has no schema
    detail: dict[str, Any] = {}


class Result(Strict):
    model: str
    case_id: str
    category: Category
    subcategory: str
    difficulty: str
    repeat: int = 0
    base_id: str | None = None
    perturbation: str | None = None
    status: Literal["ok", "timeout", "error"] = "ok"
    error: str | None = None
    prompt: str
    output: str = ""
    truncated: bool = False
    timing: Timing | None = None
    score: Score

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.model, self.case_id, self.repeat)


class ModelInfo(Strict):
    name: str
    digest: str
    size_bytes: int | None = None
    parameter_size: str | None = None
    quantization: str | None = None
    family: str | None = None


class Manifest(Strict):
    """Everything needed to repeat a run, or to tell why two runs differ."""

    run_id: str
    created_at: str
    platform_version: str
    config: BenchmarkConfig
    dataset_sha256: str
    prompt_sha256: str
    case_count: int
    models: list[ModelInfo]
    ollama_version: str | None = None
    environment: dict[str, str] = {}


class Run(Strict):
    manifest: Manifest
    results: list[Result]
