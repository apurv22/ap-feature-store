"""Unit tests for the FeatureRegistry.

Uses an in-memory SQLite engine (provided by the ``sqlite_engine`` fixture)
so that no external PostgreSQL instance is required.
"""

from datetime import datetime, timezone

import pytest
from sqlalchemy.engine import Engine

from featurestore.exceptions import (
    FeatureStoreError,
    FeatureViewNotFound,
    SchemaIncompatibleError,
)
from featurestore.registry.registry import FeatureRegistry
from featurestore.types import (
    DataSource,
    Entity,
    FeatureDefinition,
    FeatureDtype,
    FeatureView,
    MaterializationJob,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def registry(sqlite_engine: Engine) -> FeatureRegistry:
    """Create a FeatureRegistry backed by the in-memory SQLite engine."""
    return FeatureRegistry(engine=sqlite_engine)


# ---------------------------------------------------------------------------
# apply_feature_view
# ---------------------------------------------------------------------------


class TestApplyFeatureView:
    """Tests for FeatureRegistry.apply_feature_view."""

    def test_creates_new_feature_view(
        self, registry: FeatureRegistry, sample_feature_view: FeatureView
    ) -> None:
        """Applying a feature view that does not yet exist should create it."""
        registry.apply_feature_view(sample_feature_view)

        retrieved = registry.get_feature_view(sample_feature_view.name)
        assert retrieved.name == sample_feature_view.name
        assert len(retrieved.features) == len(sample_feature_view.features)
        assert retrieved.features[0].name == "age"
        assert retrieved.features[0].dtype == FeatureDtype.INT64
        assert retrieved.features[1].name == "balance"
        assert retrieved.features[1].dtype == FeatureDtype.FLOAT64
        assert retrieved.owner == sample_feature_view.owner
        assert retrieved.description == sample_feature_view.description
        assert retrieved.ttl_seconds == sample_feature_view.ttl_seconds
        assert retrieved.source.name == sample_feature_view.source.name

    def test_updates_existing_view_non_breaking(
        self,
        registry: FeatureRegistry,
        sample_feature_view: FeatureView,
        sample_feature_view_updated: FeatureView,
    ) -> None:
        """Applying a view with new features added (non-breaking) should succeed."""
        registry.apply_feature_view(sample_feature_view)
        registry.apply_feature_view(sample_feature_view_updated)

        retrieved = registry.get_feature_view(sample_feature_view.name)
        assert len(retrieved.features) == 3
        feature_names = [f.name for f in retrieved.features]
        assert "signup_days" in feature_names
        assert retrieved.ttl_seconds == 7200
        assert retrieved.description == "Updated user feature view"

    def test_raises_schema_incompatible_for_dtype_change(
        self,
        registry: FeatureRegistry,
        sample_feature_view: FeatureView,
        sample_feature_view_breaking_dtype: FeatureView,
    ) -> None:
        """Changing a feature's dtype should raise SchemaIncompatibleError."""
        registry.apply_feature_view(sample_feature_view)

        with pytest.raises(SchemaIncompatibleError) as exc_info:
            registry.apply_feature_view(sample_feature_view_breaking_dtype)

        assert "age" in str(exc_info.value)
        assert "int64" in str(exc_info.value)
        assert "string" in str(exc_info.value)
        assert exc_info.value.feature_view == "user_features"

    def test_raises_schema_incompatible_for_removed_feature(
        self,
        registry: FeatureRegistry,
        sample_feature_view: FeatureView,
        sample_feature_view_breaking_removed: FeatureView,
    ) -> None:
        """Removing a feature should raise SchemaIncompatibleError."""
        registry.apply_feature_view(sample_feature_view)

        with pytest.raises(SchemaIncompatibleError) as exc_info:
            registry.apply_feature_view(sample_feature_view_breaking_removed)

        assert "balance" in str(exc_info.value)
        assert exc_info.value.feature_view == "user_features"

    def test_apply_multiple_views(self, registry: FeatureRegistry) -> None:
        """Multiple distinct feature views can be applied and listed."""
        fv1 = FeatureView(
            name="view_a",
            entities=["user"],
            features=[FeatureDefinition(name="f1", dtype=FeatureDtype.INT32)],
            source=DataSource(name="src_a", query="SELECT 1", timestamp_field="ts"),
        )
        fv2 = FeatureView(
            name="view_b",
            entities=["user"],
            features=[FeatureDefinition(name="f2", dtype=FeatureDtype.FLOAT32)],
            source=DataSource(name="src_b", query="SELECT 2", timestamp_field="ts"),
        )
        registry.apply_feature_view(fv1)
        registry.apply_feature_view(fv2)

        views = registry.list_feature_views()
        names = [v.name for v in views]
        assert "view_a" in names
        assert "view_b" in names


# ---------------------------------------------------------------------------
# apply_entity
# ---------------------------------------------------------------------------


class TestApplyEntity:
    """Tests for FeatureRegistry.apply_entity."""

    def test_creates_new_entity(
        self, registry: FeatureRegistry, sample_entity: Entity
    ) -> None:
        """Applying a new entity should succeed without error."""
        registry.apply_entity(sample_entity)
        # No direct get_entity API, so we just verify no exception was raised.
        # Re-applying should also succeed (update path).
        registry.apply_entity(sample_entity)

    def test_updates_existing_entity(
        self, registry: FeatureRegistry, sample_entity: Entity
    ) -> None:
        """Applying an entity again with changed fields should update it."""
        registry.apply_entity(sample_entity)

        updated = Entity(
            name="user",
            join_key="user_uuid",
            value_type=FeatureDtype.INT64,
            description="Updated user entity",
        )
        registry.apply_entity(updated)
        # If no exception, update succeeded.


# ---------------------------------------------------------------------------
# get_feature_view
# ---------------------------------------------------------------------------


class TestGetFeatureView:
    """Tests for FeatureRegistry.get_feature_view."""

    def test_returns_correct_data(
        self, registry: FeatureRegistry, sample_feature_view: FeatureView
    ) -> None:
        """Getting an existing view should return all stored fields."""
        registry.apply_feature_view(sample_feature_view)
        retrieved = registry.get_feature_view("user_features")

        assert retrieved.name == "user_features"
        assert retrieved.entities == ["user"]
        assert len(retrieved.features) == 2
        assert retrieved.source.query == "SELECT * FROM users"
        assert retrieved.source.timestamp_field == "event_timestamp"

    def test_raises_feature_view_not_found(
        self, registry: FeatureRegistry
    ) -> None:
        """Getting a non-existent view should raise FeatureViewNotFound."""
        with pytest.raises(FeatureViewNotFound) as exc_info:
            registry.get_feature_view("nonexistent_view")

        assert exc_info.value.name == "nonexistent_view"
        assert "nonexistent_view" in str(exc_info.value)


# ---------------------------------------------------------------------------
# list_feature_views
# ---------------------------------------------------------------------------


class TestListFeatureViews:
    """Tests for FeatureRegistry.list_feature_views."""

    def test_returns_empty_when_no_views(
        self, registry: FeatureRegistry
    ) -> None:
        """Listing views when none exist should return an empty list."""
        views = registry.list_feature_views()
        assert views == []

    def test_returns_all_views(self, registry: FeatureRegistry) -> None:
        """Listing views should return all registered views."""
        for i in range(3):
            fv = FeatureView(
                name=f"view_{i}",
                entities=["user"],
                features=[
                    FeatureDefinition(name="feat", dtype=FeatureDtype.INT32)
                ],
                source=DataSource(
                    name=f"src_{i}", query="SELECT 1", timestamp_field="ts"
                ),
            )
            registry.apply_feature_view(fv)

        views = registry.list_feature_views()
        assert len(views) == 3
        names = sorted(v.name for v in views)
        assert names == ["view_0", "view_1", "view_2"]


# ---------------------------------------------------------------------------
# record_materialization and update_materialization_status
# ---------------------------------------------------------------------------


class TestMaterialization:
    """Tests for materialization job recording and status updates."""

    def test_record_materialization_returns_id(
        self, registry: FeatureRegistry, sample_feature_view: FeatureView
    ) -> None:
        """Recording a materialization job should return a positive integer ID."""
        # The FK constraint requires the feature view to exist first.
        registry.apply_feature_view(sample_feature_view)

        job = MaterializationJob(
            feature_view="user_features",
            start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
        )
        job_id = registry.record_materialization(job)

        assert isinstance(job_id, int)
        assert job_id > 0

    def test_update_materialization_status(
        self, registry: FeatureRegistry, sample_feature_view: FeatureView
    ) -> None:
        """Updating a materialization job status should succeed."""
        registry.apply_feature_view(sample_feature_view)

        job = MaterializationJob(
            feature_view="user_features",
            start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
        )
        job_id = registry.record_materialization(job)

        registry.update_materialization_status(job_id, "complete", 5000)
        # No exception means success.

    def test_update_nonexistent_job_raises(
        self, registry: FeatureRegistry
    ) -> None:
        """Updating a non-existent job should raise FeatureStoreError."""
        with pytest.raises(FeatureStoreError, match="not found"):
            registry.update_materialization_status(99999, "complete", 0)

    def test_record_multiple_jobs(
        self, registry: FeatureRegistry, sample_feature_view: FeatureView
    ) -> None:
        """Multiple materialization jobs can be recorded for the same view."""
        registry.apply_feature_view(sample_feature_view)

        ids = []
        for day in range(1, 4):
            job = MaterializationJob(
                feature_view="user_features",
                start_time=datetime(2024, 1, day, tzinfo=timezone.utc),
                end_time=datetime(2024, 1, day + 1, tzinfo=timezone.utc),
            )
            ids.append(registry.record_materialization(job))

        # All IDs should be unique.
        assert len(set(ids)) == 3


# ---------------------------------------------------------------------------
# record_lineage and get_lineage
# ---------------------------------------------------------------------------


class TestLineage:
    """Tests for lineage recording and retrieval."""

    def test_record_and_get_lineage(
        self, registry: FeatureRegistry, sample_feature_view: FeatureView
    ) -> None:
        """Recording lineage and then retrieving it should return the entries."""
        registry.apply_feature_view(sample_feature_view)

        source_info = {"table": "users", "schema": "public", "version": 1}
        registry.record_lineage("user_features", source_info)

        lineage = registry.get_lineage("user_features")
        assert len(lineage) == 1
        assert lineage[0]["source_info"] == source_info
        assert lineage[0]["recorded_at"] is not None

    def test_get_lineage_empty(self, registry: FeatureRegistry) -> None:
        """Getting lineage for a view with none recorded should return empty."""
        lineage = registry.get_lineage("nonexistent_view")
        assert lineage == []

    def test_multiple_lineage_entries(
        self, registry: FeatureRegistry, sample_feature_view: FeatureView
    ) -> None:
        """Multiple lineage entries should all be retrievable."""
        registry.apply_feature_view(sample_feature_view)

        for i in range(3):
            registry.record_lineage(
                "user_features",
                {"table": "users", "version": i},
            )

        lineage = registry.get_lineage("user_features")
        assert len(lineage) == 3
        # Lineage is ordered by recorded_at DESC, so the latest entry is first.
        versions = [entry["source_info"]["version"] for entry in lineage]
        assert versions == [2, 1, 0]
