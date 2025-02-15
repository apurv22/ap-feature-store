"""Unit tests for core domain models (types.py) and schema validation.

Validates that Pydantic models enforce constraints, provide correct defaults,
and reject invalid input.
"""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from featurestore.types import (
    DataSource,
    Entity,
    FeatureDefinition,
    FeatureDtype,
    FeatureView,
    MaterializationJob,
)


# ---------------------------------------------------------------------------
# FeatureDtype
# ---------------------------------------------------------------------------


class TestFeatureDtype:
    """Tests for the FeatureDtype enum."""

    def test_all_enum_values_exist(self) -> None:
        """All expected data type values should be present in the enum."""
        expected = {
            "int32",
            "int64",
            "float32",
            "float64",
            "string",
            "bool",
            "bytes",
            "unix_timestamp",
        }
        actual = {member.value for member in FeatureDtype}
        assert actual == expected

    def test_enum_is_str_subclass(self) -> None:
        """FeatureDtype members should be usable as strings."""
        assert isinstance(FeatureDtype.INT32, str)
        assert FeatureDtype.INT64 == "int64"

    def test_enum_from_value(self) -> None:
        """Creating a FeatureDtype from a valid string value should work."""
        dtype = FeatureDtype("float32")
        assert dtype is FeatureDtype.FLOAT32

    def test_invalid_enum_value_raises(self) -> None:
        """Creating a FeatureDtype from an invalid string should raise ValueError."""
        with pytest.raises(ValueError):
            FeatureDtype("invalid_type")


# ---------------------------------------------------------------------------
# FeatureDefinition
# ---------------------------------------------------------------------------


class TestFeatureDefinition:
    """Tests for the FeatureDefinition Pydantic model."""

    def test_valid_feature_definition(self) -> None:
        """A fully specified FeatureDefinition should be valid."""
        fd = FeatureDefinition(
            name="age",
            dtype=FeatureDtype.INT64,
            description="User age in years",
            tags={"team": "ml"},
            owner="data-team",
        )
        assert fd.name == "age"
        assert fd.dtype == FeatureDtype.INT64
        assert fd.description == "User age in years"
        assert fd.tags == {"team": "ml"}
        assert fd.owner == "data-team"

    def test_feature_definition_defaults(self) -> None:
        """Optional fields should have sensible defaults."""
        fd = FeatureDefinition(name="balance", dtype=FeatureDtype.FLOAT64)
        assert fd.description == ""
        assert fd.tags == {}
        assert fd.owner == ""

    def test_feature_definition_missing_name_raises(self) -> None:
        """Omitting required field 'name' should raise ValidationError."""
        with pytest.raises(ValidationError):
            FeatureDefinition(dtype=FeatureDtype.INT32)  # type: ignore[call-arg]

    def test_feature_definition_missing_dtype_raises(self) -> None:
        """Omitting required field 'dtype' should raise ValidationError."""
        with pytest.raises(ValidationError):
            FeatureDefinition(name="age")  # type: ignore[call-arg]

    def test_feature_definition_invalid_dtype_raises(self) -> None:
        """Passing an invalid dtype value should raise ValidationError."""
        with pytest.raises(ValidationError):
            FeatureDefinition(name="age", dtype="not_a_type")  # type: ignore[arg-type]

    def test_feature_definition_model_dump(self) -> None:
        """model_dump should produce a serializable dictionary."""
        fd = FeatureDefinition(name="x", dtype=FeatureDtype.BOOL)
        dumped = fd.model_dump()
        assert dumped["name"] == "x"
        assert dumped["dtype"] == FeatureDtype.BOOL


# ---------------------------------------------------------------------------
# Entity
# ---------------------------------------------------------------------------


class TestEntity:
    """Tests for the Entity Pydantic model."""

    def test_valid_entity(self) -> None:
        """A fully specified Entity should be valid."""
        entity = Entity(
            name="user",
            description="Application user",
            join_key="user_id",
            value_type=FeatureDtype.STRING,
        )
        assert entity.name == "user"
        assert entity.join_key == "user_id"
        assert entity.value_type == FeatureDtype.STRING
        assert entity.description == "Application user"

    def test_entity_defaults(self) -> None:
        """Optional fields should default correctly."""
        entity = Entity(name="txn", join_key="txn_id")
        assert entity.description == ""
        assert entity.value_type == FeatureDtype.STRING

    def test_entity_missing_join_key_raises(self) -> None:
        """Omitting join_key should raise ValidationError."""
        with pytest.raises(ValidationError):
            Entity(name="user")  # type: ignore[call-arg]

    def test_entity_missing_name_raises(self) -> None:
        """Omitting name should raise ValidationError."""
        with pytest.raises(ValidationError):
            Entity(join_key="user_id")  # type: ignore[call-arg]

    def test_entity_custom_value_type(self) -> None:
        """Entities can use non-default value types."""
        entity = Entity(
            name="device",
            join_key="device_id",
            value_type=FeatureDtype.INT64,
        )
        assert entity.value_type == FeatureDtype.INT64


# ---------------------------------------------------------------------------
# DataSource
# ---------------------------------------------------------------------------


class TestDataSource:
    """Tests for the DataSource Pydantic model."""

    def test_valid_data_source(self) -> None:
        """A fully specified DataSource should be valid."""
        ds = DataSource(
            name="user_table",
            query="SELECT * FROM users",
            timestamp_field="event_timestamp",
            created_timestamp_field="created_at",
        )
        assert ds.name == "user_table"
        assert ds.query == "SELECT * FROM users"
        assert ds.timestamp_field == "event_timestamp"
        assert ds.created_timestamp_field == "created_at"

    def test_data_source_defaults(self) -> None:
        """Optional created_timestamp_field should default to empty string."""
        ds = DataSource(
            name="src", query="SELECT 1", timestamp_field="ts"
        )
        assert ds.created_timestamp_field == ""

    def test_data_source_missing_required_raises(self) -> None:
        """Omitting required fields should raise ValidationError."""
        with pytest.raises(ValidationError):
            DataSource(name="src", query="SELECT 1")  # type: ignore[call-arg]

        with pytest.raises(ValidationError):
            DataSource(name="src", timestamp_field="ts")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# FeatureView
# ---------------------------------------------------------------------------


class TestFeatureView:
    """Tests for the FeatureView Pydantic model."""

    def test_valid_feature_view_all_fields(self) -> None:
        """A FeatureView with all fields specified should be valid."""
        fv = FeatureView(
            name="txn_features",
            entities=["user", "merchant"],
            features=[
                FeatureDefinition(name="amount", dtype=FeatureDtype.FLOAT64),
                FeatureDefinition(name="is_fraud", dtype=FeatureDtype.BOOL),
            ],
            source=DataSource(
                name="txn_table",
                query="SELECT * FROM transactions",
                timestamp_field="event_ts",
                created_timestamp_field="created_ts",
            ),
            ttl_seconds=7200,
            tags={"env": "production", "team": "fraud"},
            owner="fraud-team",
            description="Transaction features for fraud detection",
        )
        assert fv.name == "txn_features"
        assert len(fv.entities) == 2
        assert len(fv.features) == 2
        assert fv.ttl_seconds == 7200
        assert fv.owner == "fraud-team"
        assert fv.tags["env"] == "production"

    def test_feature_view_defaults(self) -> None:
        """Optional fields should have correct defaults."""
        fv = FeatureView(
            name="minimal",
            entities=["user"],
            features=[
                FeatureDefinition(name="f1", dtype=FeatureDtype.INT32),
            ],
            source=DataSource(
                name="src", query="SELECT 1", timestamp_field="ts"
            ),
        )
        assert fv.ttl_seconds == 86400
        assert fv.tags == {}
        assert fv.owner == ""
        assert fv.description == ""

    def test_feature_view_missing_entities_raises(self) -> None:
        """Omitting entities should raise ValidationError."""
        with pytest.raises(ValidationError):
            FeatureView(  # type: ignore[call-arg]
                name="v",
                features=[
                    FeatureDefinition(name="f", dtype=FeatureDtype.INT32)
                ],
                source=DataSource(
                    name="s", query="SELECT 1", timestamp_field="ts"
                ),
            )

    def test_feature_view_missing_features_raises(self) -> None:
        """Omitting features should raise ValidationError."""
        with pytest.raises(ValidationError):
            FeatureView(  # type: ignore[call-arg]
                name="v",
                entities=["user"],
                source=DataSource(
                    name="s", query="SELECT 1", timestamp_field="ts"
                ),
            )

    def test_feature_view_missing_source_raises(self) -> None:
        """Omitting source should raise ValidationError."""
        with pytest.raises(ValidationError):
            FeatureView(  # type: ignore[call-arg]
                name="v",
                entities=["user"],
                features=[
                    FeatureDefinition(name="f", dtype=FeatureDtype.INT32)
                ],
            )

    def test_feature_view_serialization_roundtrip(self) -> None:
        """model_dump / model_validate should round-trip cleanly."""
        fv = FeatureView(
            name="rt_test",
            entities=["e1"],
            features=[
                FeatureDefinition(name="f1", dtype=FeatureDtype.FLOAT32),
            ],
            source=DataSource(
                name="s1", query="SELECT 1", timestamp_field="ts"
            ),
            ttl_seconds=300,
        )
        data = fv.model_dump()
        reconstructed = FeatureView.model_validate(data)
        assert reconstructed == fv


# ---------------------------------------------------------------------------
# MaterializationJob
# ---------------------------------------------------------------------------


class TestMaterializationJob:
    """Tests for the MaterializationJob Pydantic model."""

    def test_default_values(self) -> None:
        """Default status, rows_written, and created_at should be set."""
        job = MaterializationJob(
            feature_view="user_features",
            start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
        )
        assert job.status == "pending"
        assert job.rows_written == 0
        assert isinstance(job.created_at, datetime)

    def test_explicit_values(self) -> None:
        """Explicitly provided values should override defaults."""
        created = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        job = MaterializationJob(
            feature_view="txn_features",
            start_time=datetime(2024, 6, 1, tzinfo=timezone.utc),
            end_time=datetime(2024, 6, 15, tzinfo=timezone.utc),
            status="complete",
            rows_written=50000,
            created_at=created,
        )
        assert job.status == "complete"
        assert job.rows_written == 50000
        assert job.created_at == created
        assert job.feature_view == "txn_features"

    def test_missing_required_fields_raises(self) -> None:
        """Omitting required fields should raise ValidationError."""
        with pytest.raises(ValidationError):
            MaterializationJob(  # type: ignore[call-arg]
                feature_view="fv",
                start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
                # missing end_time
            )

        with pytest.raises(ValidationError):
            MaterializationJob(  # type: ignore[call-arg]
                start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
                end_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
                # missing feature_view
            )

    def test_serialization(self) -> None:
        """model_dump should produce a serializable dictionary."""
        job = MaterializationJob(
            feature_view="fv",
            start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
            status="running",
            rows_written=100,
        )
        data = job.model_dump()
        assert data["feature_view"] == "fv"
        assert data["status"] == "running"
        assert data["rows_written"] == 100
