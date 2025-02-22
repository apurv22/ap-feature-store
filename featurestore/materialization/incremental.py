"""Incremental materializer that resumes from the last successful job.

The ``IncrementalMaterializer`` wraps the :class:`BatchMaterializer` and
automatically determines the time range for each run by looking up the most
recent successful materialization in the registry. This eliminates the need
for callers to track offsets manually and ensures no data gaps between runs.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from featurestore.exceptions import MaterializationError
from featurestore.materialization.materializer import BatchMaterializer
from featurestore.registry.registry import FeatureRegistry
from featurestore.store.base import OfflineStore, OnlineStore
from featurestore.store.snapshot.s3 import S3SnapshotStore

logger = logging.getLogger(__name__)

#: Default lookback period when no previous materialization job exists.
DEFAULT_LOOKBACK_HOURS: int = 24


class IncrementalMaterializer:
    """Materializer that automatically resumes from the last successful run.

    On each invocation of :meth:`materialize_incremental`, the materializer
    queries the registry for the most recent successful materialization job
    for the given feature view. If a previous job is found, the new run starts
    from that job's ``end_time``. Otherwise, a default lookback of
    :data:`DEFAULT_LOOKBACK_HOURS` hours is used.

    Args:
        registry: The feature registry for looking up feature view definitions
            and querying job history.
        offline_store: The offline store to read historical feature data from.
        online_store: The online store to write feature values to.
        snapshot_store: An optional S3 snapshot store for persisting snapshots.
        default_lookback_hours: Number of hours to look back when no previous
            successful job exists. Defaults to 24.
        batch_size: Maximum number of rows per batch written to the online
            store. Defaults to 10,000.
    """

    def __init__(
        self,
        registry: FeatureRegistry,
        offline_store: OfflineStore,
        online_store: OnlineStore,
        snapshot_store: S3SnapshotStore | None = None,
        default_lookback_hours: int = DEFAULT_LOOKBACK_HOURS,
        batch_size: int = 10_000,
    ) -> None:
        self._registry = registry
        self._batch_materializer = BatchMaterializer(
            registry=registry,
            offline_store=offline_store,
            online_store=online_store,
            snapshot_store=snapshot_store,
        )
        self._default_lookback_hours = default_lookback_hours
        self._batch_size = batch_size

    def materialize_incremental(self, feature_view_name: str) -> int:
        """Run an incremental materialization for a feature view.

        Determines the appropriate time window by consulting the registry for
        the last successful materialization job, then delegates to the
        :class:`BatchMaterializer` for the actual data movement.

        Steps:

        1. Query the registry for the last successful materialization job.
        2. If found, set ``start_time`` to that job's ``end_time``.
        3. If not found, set ``start_time`` to ``now - default_lookback_hours``.
        4. Set ``end_time`` to the current UTC time.
        5. Delegate to :meth:`BatchMaterializer.materialize`.

        Args:
            feature_view_name: Name of the feature view to materialize.

        Returns:
            The total number of rows written to the online store.

        Raises:
            MaterializationError: If determining the time range or the
                underlying materialization fails.
        """
        logger.info(
            "Starting incremental materialization for '%s'",
            feature_view_name,
        )

        end_time = datetime.now(timezone.utc)

        # Step 1: Look up the last successful job
        try:
            last_job = self._registry.get_last_successful_materialization(
                feature_view_name
            )
        except Exception as exc:
            raise MaterializationError(
                f"Failed to query last successful materialization for "
                f"'{feature_view_name}': {exc}"
            ) from exc

        # Step 2 & 3: Determine start_time
        if last_job is not None:
            start_time = last_job.end_time
            # Ensure timezone awareness
            if start_time.tzinfo is None:
                start_time = start_time.replace(tzinfo=timezone.utc)
            logger.info(
                "Found last successful job for '%s' ending at %s; "
                "resuming from that point",
                feature_view_name,
                start_time.isoformat(),
            )
        else:
            start_time = end_time - timedelta(hours=self._default_lookback_hours)
            logger.info(
                "No previous successful job found for '%s'; "
                "using default lookback of %d hours (start_time=%s)",
                feature_view_name,
                self._default_lookback_hours,
                start_time.isoformat(),
            )

        # Guard: start_time must be before end_time
        if start_time >= end_time:
            logger.info(
                "Start time %s is not before end time %s for '%s'; "
                "nothing to materialize",
                start_time.isoformat(),
                end_time.isoformat(),
                feature_view_name,
            )
            return 0

        # Step 4 & 5: Delegate to the batch materializer
        logger.info(
            "Incremental materialization for '%s': %s to %s",
            feature_view_name,
            start_time.isoformat(),
            end_time.isoformat(),
        )

        rows_written = self._batch_materializer.materialize(
            feature_view_name=feature_view_name,
            start_time=start_time,
            end_time=end_time,
            batch_size=self._batch_size,
        )

        logger.info(
            "Incremental materialization completed for '%s': %d rows written",
            feature_view_name,
            rows_written,
        )

        return rows_written
