"""Response schemas for aggregate customer intelligence."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )


class CustomerMetadata(CustomerSchema):

    SnapshotDate: str

    Customers: int

    ObservationWindowDays: int

    PredictionWindowDays: int

    PredictionEndExclusive: str

    ModelFamily: str

    CalibrationMethod: str

    ClassificationThreshold: float

    Currency: Literal["GBP"]

    SnapshotType: Literal["Historical"]

    FutureOutcomesAvailable: Literal[False]

    CustomerLevelDataPublic: Literal[False]

    RetentionEffectivenessValidated: Literal[False]

    InterpretationWarning: str


class PortfolioRecord(CustomerSchema):

    SnapshotDate: str

    Customers: int = Field(gt=0)

    FlaggedCustomers: int = Field(ge=0)

    FlaggedCustomerPct: float = Field(ge=0, le=100)

    MeanChurnProbability: float = Field(ge=0, le=1)

    HistoricalRevenue: float = Field(ge=0)

    FlaggedHistoricalRevenue: float = Field(ge=0)

    CriticalRetentionCustomers: int = Field(ge=0)

    ObservedFutureOutcomesAvailable: Literal[False]

    Currency: Literal["GBP"]

    SnapshotType: Literal["Historical"]


class CustomerGroupRecord(CustomerSchema):

    Customers: int = Field(gt=0)

    FlaggedCustomers: int = Field(ge=0)

    MeanChurnProbability: float = Field(ge=0, le=1)

    HistoricalRevenue: float = Field(ge=0)

    MeanRecency: float = Field(ge=0)

    MeanFrequency: float = Field(ge=0)

    MeanRFMScore: float = Field(ge=3, le=12)

    FlaggedHistoricalRevenue: float = Field(ge=0)

    FlaggedCustomerPct: float = Field(ge=0, le=100)

    CustomerSharePct: float = Field(ge=0, le=100)

    RevenueSharePct: float = Field(ge=0, le=100)

    SnapshotDate: str

    Currency: Literal["GBP"]

    SnapshotType: Literal["Historical"]


class RFMSegmentRecord(CustomerGroupRecord):

    CustomerSegment: str


class ClusterRecord(CustomerGroupRecord):

    ClusterID: int = Field(ge=0)


class RetentionRecord(CustomerGroupRecord):

    RetentionPriority: str


class CustomerValueRecord(CustomerGroupRecord):

    CustomerValueClass: Literal[
        "High",
        "Medium",
        "Low",
    ]


class CustomerSummaryResponse(CustomerSchema):

    metadata: CustomerMetadata

    summary: PortfolioRecord


class SegmentResponse(CustomerSchema):

    metadata: CustomerMetadata

    count: int

    records: list[RFMSegmentRecord]


class ClusterResponse(CustomerSchema):

    metadata: CustomerMetadata

    count: int

    records: list[ClusterRecord]


class RetentionResponse(CustomerSchema):

    metadata: CustomerMetadata

    count: int

    records: list[RetentionRecord]


class CustomerValueResponse(CustomerSchema):

    metadata: CustomerMetadata

    count: int

    records: list[CustomerValueRecord]


class CustomerIntelligenceResponse(CustomerSchema):

    metadata: CustomerMetadata

    summary: PortfolioRecord

    segments: list[RFMSegmentRecord]

    clusters: list[ClusterRecord]

    retention: list[RetentionRecord]

    value: list[CustomerValueRecord]