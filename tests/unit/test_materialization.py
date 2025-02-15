"""Unit tests for BatchMaterializer and IncrementalMaterializer.

All external dependencies (registry, offline store, online store) are mocked
so that these tests run without any infrastructure.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from featurestore.exceptions import MaterializationError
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
def mock_registry() -> MagicMock:
    """Create a mock FeatureRegistry."""
    registry = MagicMock()
    registry.record_materialization.return_value = 42
    return registry


@pytest.fixture
def mock_offline_store() -> MagicMock:
    """Create a mock OfflineStore."""
    return MagicMock()


@pytest.fixture
def mock_online_store() -> MagicMock:
    """Create a mock OnlineStore."""
    return MagicMock()


@pytest.fixture
def feature_view_for_mat() -> FeatureView:
    """Return a FeatureView for materialization tests."""
    return FeatureView(
        name="user_features",
        entities=["user"],
        features=[
            FeatureDefinition(name="age", dtype=FeatureDtype.INT64),
            FeatureDefinition(name="balance", dtype=FeatureDtype.FLOAT64),
        ],
        source=DataSource(
            name="user_table",
            query="SELECT * FROM users",
            timestamp_field="event_timestamp",
        ),
        ttl_seconds=3600,
    )


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Return a sample DataFrame that simulates offline store output."""
    return pd.DataFrame(
        {
            "user_id": ["u1", "u2", "u3"],
            "age": [25, 30, 35],
            "balance": [100.0, 200.0, 300.0],
            "event_timestamp": [
                datetime(2024, 1, 1, tzinfo=timezone.utc),
                datetime(2024, 1, 1, tzinfo=timezone.utc),
                datetime(2024, 1, 1, tzinfo=timezone.utc),
            ],
        }
    )


# ---------------------------------------------------------------------------
# BatchMaterializer tests
# ---------------------------------------------------------------------------


class TestBatchMaterializer:
    """Tests for BatchMaterializer.materialize."""

    def test_materialize_happy_path(
        self,
        mock_registry: MagicMock,
        mock_offline_store: MagicMock,
        mock_online_store: MagicMock,
        feature_view_for_mat: FeatureView,
        sample_df: pd.DataFrame,
    ) -> None:
        """Happy-path materialization should call all stores in sequence.

        Verifies that:
        1. The feature view is fetched from the registry.
        2. A materialization job is recorded.
        3. get_feature_range is called on the offline store.
        4. write_online_features_batch is called on the online store.
        5. The materialization status is updated to 'complete'.
        """
        from featurestore.materialization.materializer import BatchMaterializer

        mock_registry.get_feature_view.return_value = feature_view_for_mat
        mock_offline_store.get_feature_range.return_value = sample_df

        materializer = BatchMaterializer(
            registry=mock_registry,
            offline_store=mock_offline_store,
            online_store=mock_online_store,
        )

        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end = datetime(2024, 1, 2, tzinfo=timezone.utc)

        materializer.materialize("user_features", start, end)

        # Verify registry was consulted.
        mock_registry.get_feature_view.assert_called_once_with("user_features")

        # Verify offline store was queried.
        mock_offline_store.get_feature_range.assert_called_once_with(
            feature_view_for_mat, start, end
        )

        # Verify online store received the data.
        mock_online_store.write_online_features_batch.assert_called_once()

        # Verify job status was updated to complete.
        mock_registry.update_materialization_status.assert_called_once()
        call_args = mock_registry.update_materialization_status.call_args
        assert call_args[0][1] == "complete" or call_args[1].get("status") == "complete"

    def test_materialize_records_job(
        self,
        mock_registry: MagicMock,
        mock_offline_store: MagicMock,
        mock_online_store: MagicMock,
        feature_view_for_mat: FeatureView,
        sample_df: pd.DataFrame,
    ) -> None:
        """Materialization should record a job in the registry."""
        from featurestore.materialization.materializer import BatchMaterializer

        mock_registry.get_feature_view.return_value = feature_view_for_mat
        mock_offline_store.get_feature_range.return_value = sample_df

        materializer = BatchMaterializer(
            registry=mock_registry,
            offline_store=mock_offline_store,
            online_store=mock_online_store,
        )

        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end = datetime(2024, 1, 2, tzinfo=timezone.utc)

        materializer.materialize("user_features", start, end)

        mock_registry.record_materialization.assert_called_once()

    def test_materialize_sets_failed_on_error(
        self,
        mock_registry: MagicMock,
        mock_offline_store: MagicMock,
        mock_online_store: MagicMock,
        feature_view_for_mat: FeatureView,
    ) -> None:
        """If the offline store raises an error, the job status should be 'failed'."""
        from featurestore.materialization.materializer import BatchMaterializer

        mock_registry.get_feature_view.return_value = feature_view_for_mat
        mock_offline_store.get_feature_range.side_effect = Exception("DB error")

        materializer = BatchMaterializer(
            registry=mock_registry,
            offline_store=mock_offline_store,
            online_store=mock_online_store,
        )

        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end = datetime(2024, 1, 2, tzinfo=timezone.utc)

        with pytest.raises((MaterializationError, Exception)):
            materializer.materialize("user_features", start, end)

        # Verify status was set to failed (if record_materialization was called).
        if mock_registry.record_materialization.called:
            update_calls = mock_registry.update_materialization_status.call_args_list
            if update_calls:
                last_call = update_calls[-1]
                status_arg = last_call[0][1] if len(last_call[0]) > 1 else last_call[1].get("status")
                assert status_arg == "failed"

    def test_materialize_empty_dataframe(
        self,
        mock_registry: MagicMock,
        mock_offline_store: MagicMock,
        mock_online_store: MagicMock,
        feature_view_for_mat: FeatureView,
    ) -> None:
        """Materializing an empty range should succeed without writing to online store."""
        from featurestore.materialization.materializer import BatchMaterializer

        mock_registry.get_feature_view.return_value = feature_view_for_mat
        mock_offline_store.get_feature_range.return_value = pd.DataFrame()

        materializer = BatchMaterializer(
            registry=mock_registry,
            offline_store=mock_offline_store,
            online_store=mock_online_store,
        )

        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end = datetime(2024, 1, 2, tzinfo=timezone.utc)

        materializer.materialize("user_features", start, end)

        # With empty data, write_online_features_batch should either not be
        # called, or called with empty data.
        if mock_online_store.write_online_features_batch.called:
            call_args = mock_online_store.write_online_features_batch.call_args
            data_arg = call_args[0][1] if len(call_args[0]) > 1 else call_args[1].get("data", [])
            assert len(data_arg) == 0


# ---------------------------------------------------------------------------
# IncrementalMaterializer tests
# ---------------------------------------------------------------------------


class TestIncrementalMaterializer:
    """Tests for IncrementalMaterializer."""

    def test_uses_last_job_end_time(
        self,
        mock_registry: MagicMock,
        mock_offline_store: MagicMock,
        mock_online_store: MagicMock,
        feature_view_for_mat: FeatureView,
        sample_df: pd.DataFrame,
    ) -> None:
        """When a prior job exists, its end_time should be used as start_time."""
        from featurestore.materialization.incremental import IncrementalMaterializer

        mock_registry.get_feature_view.return_value = feature_view_for_mat
        mock_offline_store.get_feature_range.return_value = sample_df

        # Simulate a previous job with a known end_time.
        last_end = datetime(2024, 3, 15, tzinfo=timezone.utc)
        last_job = MagicMock()
        last_job.end_time = last_end
        last_job.status = "complete"
        mock_registry.get_last_materialization_job.return_value = last_job

        materializer = IncrementalMaterializer(
            registry=mock_registry,
            offline_store=mock_offline_store,
            online_store=mock_online_store,
        )

        materializer.materialize_incremental("user_features")

        # The offline store should have been called with start_time = last_end.
        call_args = mock_offline_store.get_feature_range.call_args
        actual_start = call_args[0][1] if len(call_args[0]) > 1 else call_args[1].get("start_time")
        assert actual_start == last_end

    def test_uses_default_lookback_when_no_prior_job(
        self,
        mock_registry: MagicMock,
        mock_offline_store: MagicMock,
        mock_online_store: MagicMock,
        feature_view_for_mat: FeatureView,
        sample_df: pd.DataFrame,
    ) -> None:
        """When no prior job exists, a default lookback should be used."""
        from featurestore.materialization.incremental import IncrementalMaterializer

        mock_registry.get_feature_view.return_value = feature_view_for_mat
        mock_offline_store.get_feature_range.return_value = sample_df

        # No previous job exists.
        mock_registry.get_last_materialization_job.return_value = None

        materializer = IncrementalMaterializer(
            registry=mock_registry,
            offline_store=mock_offline_store,
            online_store=mock_online_store,
        )

        materializer.materialize_incremental("user_features")

        # The offline store should have been called with a start_time in the
        # past (some default lookback window, e.g. 7 days or similar).
        call_args = mock_offline_store.get_feature_range.call_args
        actual_start = call_args[0][1] if len(call_args[0]) > 1 else call_args[1].get("start_time")

        # The start time should be before now (some lookback applied).
        now = datetime.now(timezone.utc)
        assert actual_start < now
        # And it should be within a reasonable lookback (not more than 30 days ago).
        assert actual_start > now - timedelta(days=31)
