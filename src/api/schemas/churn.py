"""Input and output schemas for customer churn prediction."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChurnSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        strict=True,
    )


class ChurnFeatures(ChurnSchema):

    Recency: int = Field(ge=0)

    Frequency: int = Field(ge=1)

    Monetary: float = Field(ge=0)

    AverageOrderValue: float = Field(ge=0)

    CustomerTenure: int = Field(ge=0)

    TotalQuantity: int = Field(ge=1)

    UniqueProducts: int = Field(ge=1)

    PurchaseDays: int = Field(ge=1)

    AveragePurchaseInterval: float = Field(ge=0)

    PurchaseIntervalStd: float = Field(ge=0)

    MaxPurchaseInterval: float = Field(ge=0)

    HasRepeatPurchaseDays: Literal[0, 1]

    AverageBasketSize: float = Field(ge=0)

    OrderValueStd: float = Field(ge=0)

    Recent30DayOrders: int = Field(ge=0)

    Recent60DayOrders: int = Field(ge=0)

    Recent30DayRevenue: float = Field(ge=0)

    Recent60DayRevenue: float = Field(ge=0)

    RevenueMomentum: float

    OrderMomentum: float


class ChurnBatchRequest(ChurnSchema):

    customers: list[ChurnFeatures] = Field(
        min_length=1,
        max_length=100,
    )


class ChurnPrediction(ChurnSchema):

    RawChurnProbability: float = Field(ge=0, le=1)

    ChurnProbability: float = Field(ge=0, le=1)

    PredictedChurn: Literal[0, 1]

    ClassificationThreshold: float = Field(ge=0, le=1)


class ChurnMetadata(ChurnSchema):

    ModelFamily: str

    CandidateID: str

    ArtifactVersion: str

    CalibrationMethod: str

    ThresholdPolicy: str

    Threshold: float

    FeatureCount: int

    FeatureColumns: list[str]

    ObservationWindowDays: int

    PredictionHorizonDays: int

    TrainingRows: int

    CalibrationRows: int

    TrainCutoff: str

    ValidationCutoff: str

    TestCutoff: str

    PredictionDefinition: str

    IntendedUse: str

    CalibrationWarning: str

    HistoricalModel: Literal[True]


class ChurnPredictionResponse(ChurnSchema):

    metadata: ChurnMetadata

    prediction: ChurnPrediction


class ChurnBatchResponse(ChurnSchema):

    metadata: ChurnMetadata

    count: int

    predictions: list[ChurnPrediction]


class ChurnFeatureResponse(ChurnSchema):

    feature_count: int

    feature_columns: list[str]

    input_schema: dict