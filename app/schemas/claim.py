from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ClaimType = Literal["collision", "comprehensive", "liability", "uninsured_motorist", "other"]
StateCode = Literal["TX", "CA", "FL"]


class SupportingDocument(BaseModel):
    """Text of a document the claimant attached (estimate, police report...).
    Always treated as untrusted DATA, never as instructions."""

    name: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=20_000)


class ClaimSubmission(BaseModel):
    claim_id: str = Field(min_length=1, max_length=100)
    policy_id: str = Field(min_length=1, max_length=100)
    state: StateCode
    claim_type: ClaimType
    loss_date: date
    description: str = Field(min_length=10, max_length=10_000)
    claimed_amount: float = Field(gt=0, le=10_000_000)
    claimant_name: str | None = Field(default=None, max_length=200)
    claimant_email: str | None = Field(default=None, max_length=320)
    claimant_phone: str | None = Field(default=None, max_length=50)
    supporting_documents: list[SupportingDocument] = Field(default_factory=list, max_length=5)

    @field_validator("policy_id", "claim_id")
    @classmethod
    def normalize_identifier(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("policy_id")
    @classmethod
    def upper_policy_id(cls, value: str) -> str:
        return value.upper()

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str) -> str:
        return " ".join(value.split())

    @field_validator("loss_date")
    @classmethod
    def loss_date_not_in_future(cls, value: date) -> date:
        if value > date.today():
            raise ValueError("loss_date cannot be in the future")
        if value.year < 1990:
            raise ValueError("loss_date is implausibly old")
        return value
