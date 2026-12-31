"""Pydantic schemas that extraction outputs are validated against."""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict


def _iso_date(value: str) -> str:
    dt.datetime.strptime(value, "%Y-%m-%d")
    if len(value) != 10:
        raise ValueError("date must be YYYY-MM-DD")
    return value


def _hh_mm(value: str) -> str:
    dt.datetime.strptime(value, "%H:%M")
    if len(value) != 5:
        raise ValueError("time must be 24-hour HH:MM")
    return value


IsoDate = Annotated[str, AfterValidator(_iso_date)]
ClockTime = Annotated[str, AfterValidator(_hh_mm)]


class Extract(BaseModel):
    # strict: the string "42" is not the number 42. That mistake is what we measure.
    model_config = ConfigDict(extra="forbid", strict=True)


class Contact(Extract):
    name: str
    email: str | None
    phone: str | None
    company: str | None


class Invoice(Extract):
    invoice_number: str
    vendor: str
    issue_date: IsoDate
    currency: Literal["USD", "EUR", "GBP", "INR"]
    total: float


class Event(Extract):
    title: str
    date: IsoDate
    start_time: ClockTime
    location: str
    attendees: list[str]


class JobPosting(Extract):
    title: str
    company: str
    location: str
    remote: bool
    salary_min: int | None
    salary_max: int | None
    skills: list[str]


class SupportTicket(Extract):
    product: str
    category: Literal["billing", "bug", "feature_request", "account"]
    priority: Literal["low", "medium", "high"]
    order_id: str | None


class Person(Extract):
    name: str
    age: int
    city: str | None


SCHEMAS: dict[str, type[Extract]] = {
    cls.__name__: cls for cls in (Contact, Invoice, Event, JobPosting, SupportTicket, Person)
}


def describe(name: str) -> str:
    """One line per field, which small models follow better than raw JSON Schema."""
    lines = []
    for field, spec in SCHEMAS[name].model_json_schema()["properties"].items():
        lines.append(f'- "{field}": {_type_text(field, spec)}')
    return "\n".join(lines)


def _type_text(field: str, spec: dict) -> str:
    if "anyOf" in spec:
        return " or ".join(_type_text(field, s) for s in spec["anyOf"])
    if "enum" in spec:
        return "one of " + ", ".join(f'"{v}"' for v in spec["enum"])
    if spec["type"] == "array":
        return "array of strings"
    if spec["type"] == "string":
        if field.endswith("date"):
            return "string, date as YYYY-MM-DD"
        if field.endswith("time"):
            return "string, 24-hour time as HH:MM"
    return {"null": "null if not stated"}.get(spec["type"], spec["type"])
