"""Versioned prompt templates."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from importlib import resources

import yaml

from .models import Case, JsonCheck, SummaryCheck
from .schemas import describe


def available_versions() -> list[str]:
    root = resources.files("llm_eval") / "prompts"
    return sorted(p.name.removesuffix(".yaml") for p in root.iterdir() if p.name.endswith(".yaml"))


@lru_cache
def _source(version: str) -> str:
    if version not in available_versions():
        raise ValueError(f"unknown prompt version {version!r}; have {available_versions()}")
    return (resources.files("llm_eval") / "prompts" / f"{version}.yaml").read_text("utf-8")


def prompt_sha256(version: str) -> str:
    return hashlib.sha256(_source(version).encode()).hexdigest()


def render(case: Case, version: str = "v1") -> str:
    template = yaml.safe_load(_source(version))["templates"][case.category]
    values = {"input": case.input}
    if isinstance(case.check, JsonCheck):
        values["schema"] = describe(case.check.schema_name)
    if isinstance(case.check, SummaryCheck):
        values["max_words"] = str(case.check.max_words)
    if case.category == "robustness" and isinstance(case.check, JsonCheck):
        # Robustness cases carry their own instructions; only the field list is filled in.
        return case.input.replace("{schema}", values["schema"])
    return template.format(**values)
