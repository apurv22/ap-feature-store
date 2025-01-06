"""Core domain models for the feature store."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class FeatureDtype(str, Enum):
    """Supported data types for feature values."""

    INT32 = "int32"
    INT64 = "int64"
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    STRING = "string"
    BOOL = "bool"
    BYTES = "bytes"
    UNIX_TIMESTAMP = "unix_timestamp"


class FeatureDefinition(BaseModel):
    """Definition of a single feature within a feature view."""

    name: str
    dtype: FeatureDtype
    description: str = ""
    tags: dict[str, str] = {}
    owner: str = ""


class Entity(BaseModel):
    """An entity that features are associated with (e.g. user, transaction)."""

    name: str
    description: str = ""
    join_key: str
    value_type: FeatureDtype = FeatureDtype.STRING


class DataSource(BaseModel):
    """Configuration for a data source backing a feature view."""

    name: str
    query: str
    timestamp_field: str
    created_timestamp_field: str = ""


class FeatureView(BaseModel):
    """A collection of features derived from a single data source."""

    name: str
    entities: list[str]
    features: list[FeatureDefinition]
    source: DataSource
    ttl_seconds: int = 86400
    tags: dict[str, str] = {}
    owner: str = ""
    description: str = ""


class MaterializationJob(BaseModel):
    """Record of a materialization run."""

    feature_view: str
    start_time: datetime
    end_time: datetime
    status: str = "pending"
    rows_written: int = 0
    created_at: datetime = Field(default_factory=datetime.utcnow)
