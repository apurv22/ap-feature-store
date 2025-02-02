"""Batch materializer for copying features from the offline store to the online store.

The ``BatchMaterializer`` reads a time range of feature data from the offline
store (PostgreSQL), writes it in batches to the online store (Redis), and
optionally persists a Parquet snapshot to S3. All operations are tracked as
materialization jobs in the feature registry.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import pandas as pd

from featurestore.exceptions import FeatureStoreError, MaterializationError
from featurestore.registry.registry import FeatureRegistry
from featurestore.store.base import OfflineStore, OnlineStore
from featurestore.types import MaterializationJob

if TYPE_CHECKING:
    from featurestore.store.snapshot.s3 import S3SnapshotStore

logger = logging.getLogger(__name__)


class BatchMaterializer:
    """Materializes features from the offline store into the online store.

    The materializer fetches feature rows for a given time range, writes them
    to the online store in configurable-size batches, and records the job
    status in the registry. An optional snapshot of the full materialized
    DataFrame can be saved to S3 for auditing and recovery purposes.

    Args:
        registry: The feature registry for looking up feature view definitions
            and recording materialization job status.
        offline_store: The offline store to read historical feature data from.
        online_store: The online store to write feature values to.
        snapshot_store: An optional S3 snapshot store. When provided, a Parquet
            snapshot of the materialized data is saved after a successful run.
    """

    def __init__(
        self,
        registry: FeatureRegistry,
        offline_store: OfflineStore,
        online_store: OnlineStore,
        snapshot_store: S3SnapshotStore | None = None,
    ) -> None:
        self._registry = registry
        self._offline_store = offline_store
        self._online_store = online_store
        self._snapshot_store = snapshot_store

    def materialize(
        self,
        feature_view_name: str,
        start_time: datetime,
        end_time: datetime,
        batch_size: int = 10_000,
    ) -> int:
        """Materialize features for a feature view over a time range.

        This method performs the following steps:

        1. Records a materialization job in the registry with status ``"running"``.
        2. Retrieves the feature view definition from the registry.
        3. Fetches feature rows from the offline store for the given time range.
        4. Splits the data into chunks of ``batch_size`` rows.
        5. Writes each chunk to the online store.
        6. Optionally saves a Parquet snapshot to S3.
        7. Updates the job status to ``"completed"`` with the total row count.

        If any step fails, the job status is updated to ``"failed"`` and a
        ``MaterializationError`` is raised.

        Args:
            feature_view_name: Name of the feature view to materialize.
            start_time: Start of the time range (inclusive).
            end_time: End of the time range (inclusive).
            batch_size: Maximum number of rows per batch written to the online
                store. Defaults to 10,000.

        Returns:
            The total number of rows written to the online store.

        Raises:
            MaterializationError: If any step of the materialization fails.
        """
        logger.info(
            "Starting materialization for '%s' from %s to %s (batch_size=%d)",
            feature_view_name,
            start_time.isoformat(),
            end_time.isoformat(),
            batch_size,
        )

        # Step 1: Record the job in the registry
        job = MaterializationJob(
            feature_view=feature_view_name,
            start_time=start_time,
            end_time=end_time,
            status="running",
        )
        try:
            job_id = self._registry.record_materialization(job)
        except FeatureStoreError as exc:
            raise MaterializationError(
                f"Failed to record materialization job for "
                f"'{feature_view_name}': {exc}"
            ) from exc

        logger.info(
            "Materialization job %d created for '%s'",
            job_id,
            feature_view_name,
        )

        try:
            # Step 2: Get the feature view definition
            feature_view = self._registry.get_feature_view(feature_view_name)

            # Determine the join key from the first entity
            if not feature_view.entities:
                raise MaterializationError(
                    f"Feature view '{feature_view_name}' has no entities defined"
                )
            join_key = self._resolve_join_key(feature_view_name, feature_view.entities)

            # Step 3: Fetch feature data from the offline store
            logger.info(
                "Fetching feature data from offline store for '%s'",
                feature_view_name,
            )
            df = self._offline_store.get_feature_range(
                feature_view, start_time, end_time
            )

            if df.empty:
                logger.warning(
                    "No data found for '%s' in range %s to %s",
                    feature_view_name,
                    start_time.isoformat(),
                    end_time.isoformat(),
                )
                self._registry.update_materialization_status(
                    job_id, "completed", 0
                )
                return 0

            total_rows = len(df)
            logger.info(
                "Retrieved %d rows from offline store for '%s'",
                total_rows,
                feature_view_name,
            )

            # Step 4 & 5: Chunk and write to the online store
            rows_written = self._write_in_batches(
                feature_view_name=feature_view_name,
                df=df,
                join_key=join_key,
                ttl_seconds=feature_view.ttl_seconds,
                batch_size=batch_size,
            )

            # Step 6: Optionally save snapshot to S3
            if self._snapshot_store is not None:
                self._save_snapshot(feature_view_name, df, end_time)

            # Step 7: Update job status to completed
            self._registry.update_materialization_status(
                job_id, "completed", rows_written
            )

            logger.info(
                "Materialization completed for '%s': %d rows written (job %d)",
                feature_view_name,
                rows_written,
                job_id,
            )

            return rows_written

        except MaterializationError:
            # Already a MaterializationError, update status and re-raise
            self._update_job_failed(job_id, feature_view_name)
            raise

        except Exception as exc:
            # Wrap unexpected errors
            self._update_job_failed(job_id, feature_view_name)
            raise MaterializationError(
                f"Materialization failed for '{feature_view_name}': {exc}"
            ) from exc

    def _resolve_join_key(
        self, feature_view_name: str, entity_names: list[str]
    ) -> str:
        """Resolve the join key for a feature view from its entity definitions.

        Looks up the first entity in the registry to determine the join key
        column name. If the entity is not registered, falls back to the entity
        name itself as the join key.

        Args:
            feature_view_name: Name of the feature view (for error messages).
            entity_names: List of entity names associated with the feature view.

        Returns:
            The join key column name.
        """
        try:
            from featurestore.exceptions import FeatureStoreError as _FSError

            try:
                entity_name = entity_names[0]
                # Try to look up the entity in the registry for its join_key
                with self._registry._session() as session:
                    from featurestore.registry.models import EntityModel
                    from sqlalchemy import select as sa_select

                    entity_model = session.execute(
                        sa_select(EntityModel).where(
                            EntityModel.name == entity_name
                        )
                    ).scalar_one_or_none()

                    if entity_model is not None:
                        return entity_model.join_key

                # Fallback: use entity name as join key
                logger.debug(
                    "Entity '%s' not found in registry, using name as join key",
                    entity_name,
                )
                return entity_name
            except _FSError:
                return entity_names[0]
        except Exception:
            return entity_names[0]

    def _write_in_batches(
        self,
        feature_view_name: str,
        df: pd.DataFrame,
        join_key: str,
        ttl_seconds: int,
        batch_size: int,
    ) -> int:
        """Write a DataFrame to the online store in batches.

        Args:
            feature_view_name: Name of the feature view.
            df: The full DataFrame to write.
            join_key: The column name used as the entity identifier.
            ttl_seconds: TTL for each entry in the online store.
            batch_size: Maximum rows per batch.

        Returns:
            Total number of rows written.

        Raises:
            MaterializationError: If any batch write fails.
        """
        total_rows = len(df)
        num_batches = (total_rows + batch_size - 1) // batch_size
        rows_written = 0

        logger.info(
            "Writing %d rows in %d batches (batch_size=%d) for '%s'",
            total_rows,
            num_batches,
            batch_size,
            feature_view_name,
        )

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, total_rows)
            chunk = df.iloc[start_idx:end_idx]
            chunk_rows = chunk.to_dict(orient="records")

            try:
                self._online_store.write_online_features_batch(
                    feature_view_name,
                    chunk_rows,
                    join_key,
                    ttl_seconds,
                )
                batch_rows = len(chunk_rows)
                rows_written += batch_rows
                logger.debug(
                    "Batch %d/%d: wrote %d rows for '%s'",
                    batch_idx + 1,
                    num_batches,
                    batch_rows,
                    feature_view_name,
                )
            except Exception as exc:
                raise MaterializationError(
                    f"Failed to write batch {batch_idx + 1}/{num_batches} "
                    f"for '{feature_view_name}': {exc}"
                ) from exc

        return rows_written

    def _save_snapshot(
        self,
        feature_view_name: str,
        df: pd.DataFrame,
        timestamp: datetime,
    ) -> None:
        """Save a snapshot of the materialized data to S3.

        Errors during snapshot saving are logged but do not cause the
        materialization to fail, since the online store has already been
        updated successfully.

        Args:
            feature_view_name: Name of the feature view.
            df: The full materialized DataFrame.
            timestamp: The snapshot timestamp (typically the end_time of the
                materialization range).
        """
        try:
            snapshot_time = timestamp
            if snapshot_time.tzinfo is None:
                snapshot_time = snapshot_time.replace(tzinfo=timezone.utc)

            key = self._snapshot_store.save_snapshot(  # type: ignore[union-attr]
                feature_view_name, df, snapshot_time
            )
            logger.info(
                "Snapshot saved for '%s': %s",
                feature_view_name,
                key,
            )
        except Exception as exc:
            # Snapshot failure should not fail the materialization
            logger.error(
                "Failed to save snapshot for '%s': %s",
                feature_view_name,
                exc,
            )

    def _update_job_failed(self, job_id: int, feature_view_name: str) -> None:
        """Mark a materialization job as failed.

        Args:
            job_id: The database ID of the job to update.
            feature_view_name: Name of the feature view (for logging).
        """
        try:
            self._registry.update_materialization_status(job_id, "failed", 0)
            logger.error(
                "Materialization job %d for '%s' marked as failed",
                job_id,
                feature_view_name,
            )
        except Exception as update_exc:
            logger.error(
                "Failed to update job %d status to 'failed': %s",
                job_id,
                update_exc,
            )
