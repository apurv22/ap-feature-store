"""PostgreSQL-backed offline feature store with point-in-time correct joins."""

import logging
from datetime import datetime
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from featurestore.exceptions import FeatureStoreError
from featurestore.store.base import OfflineStore
from featurestore.types import FeatureView

logger = logging.getLogger(__name__)


class PostgresOfflineStore(OfflineStore):
    """Offline feature store backed by PostgreSQL.

    Provides point-in-time correct historical feature retrieval using
    PostgreSQL's ``DISTINCT ON`` construct, and simple time-range queries
    for batch materialization.

    Args:
        engine_or_url: Either a SQLAlchemy :class:`~sqlalchemy.engine.Engine`
            instance or a PostgreSQL connection URL string.
    """

    def __init__(self, engine_or_url: Engine | str) -> None:
        if isinstance(engine_or_url, str):
            try:
                self._engine: Engine = create_engine(engine_or_url)
            except Exception as exc:
                raise FeatureStoreError(
                    f"Failed to create database engine: {exc}"
                ) from exc
        else:
            self._engine = engine_or_url
        logger.info("PostgresOfflineStore initialized")

    @property
    def engine(self) -> Engine:
        """Return the underlying SQLAlchemy engine."""
        return self._engine

    def get_historical_features(
        self,
        entity_df: pd.DataFrame,
        feature_view: FeatureView,
        features: list[str],
    ) -> pd.DataFrame:
        """Retrieve point-in-time correct historical features.

        Uploads the entity DataFrame to a temporary table, then performs a
        ``DISTINCT ON`` join against the feature source query to obtain
        the most recent feature values available before each entity row's
        ``event_timestamp``.

        Args:
            entity_df: DataFrame containing at least a join key column and
                an ``event_timestamp`` column.
            feature_view: The feature view definition with source query,
                entity join keys, and timestamp field configuration.
            features: List of feature column names to retrieve.

        Returns:
            A DataFrame with the entity columns and the requested feature
            columns, one row per entity row.

        Raises:
            FeatureStoreError: If the entity DataFrame is missing required
                columns, or the database query fails.
        """
        if "event_timestamp" not in entity_df.columns:
            raise FeatureStoreError(
                "entity_df must contain an 'event_timestamp' column"
            )

        source_query = feature_view.source.query
        timestamp_field = feature_view.source.timestamp_field

        # Derive the join key from the first entity (convention: entity name
        # matches join key column in the source table).
        if not feature_view.entities:
            raise FeatureStoreError(
                f"Feature view '{feature_view.name}' has no entities defined"
            )
        join_key = feature_view.entities[0]

        if join_key not in entity_df.columns:
            raise FeatureStoreError(
                f"entity_df must contain the join key column '{join_key}'"
            )

        # Build the feature column selection list.
        feature_columns = ", ".join(f"f.{feat}" for feat in features)

        temp_table = f"__entity_rows_{feature_view.name}"

        logger.info(
            "Fetching historical features for feature view '%s' with %d "
            "entity rows and %d features",
            feature_view.name,
            len(entity_df),
            len(features),
        )

        try:
            with self._engine.connect() as conn:
                # Upload entity_df to a temporary table.
                entity_df.to_sql(
                    temp_table,
                    conn,
                    if_exists="replace",
                    index=False,
                    method="multi",
                )

                pit_query = text(f"""
                    SELECT DISTINCT ON (e.{join_key}, e.event_timestamp)
                        e.{join_key},
                        e.event_timestamp,
                        {feature_columns}
                    FROM {temp_table} e
                    LEFT JOIN ({source_query}) f
                        ON e.{join_key} = f.{join_key}
                        AND f.{timestamp_field} <= e.event_timestamp
                    ORDER BY
                        e.{join_key},
                        e.event_timestamp,
                        f.{timestamp_field} DESC
                """)

                result_df = pd.read_sql(pit_query, conn)

                # Clean up the temporary table.
                conn.execute(text(f"DROP TABLE IF EXISTS {temp_table}"))
                conn.commit()

            logger.info(
                "Historical feature retrieval complete: %d rows returned",
                len(result_df),
            )
            return result_df

        except FeatureStoreError:
            raise
        except Exception as exc:
            raise FeatureStoreError(
                f"Failed to retrieve historical features for "
                f"'{feature_view.name}': {exc}"
            ) from exc

    def get_feature_range(
        self,
        feature_view: FeatureView,
        start_time: datetime,
        end_time: datetime,
    ) -> pd.DataFrame:
        """Retrieve all feature rows within a time range.

        Executes the feature view's source query filtered by the given
        time window. Used primarily by the materialization pipeline.

        Args:
            feature_view: The feature view definition with source query
                and timestamp field.
            start_time: Inclusive lower bound of the time range.
            end_time: Inclusive upper bound of the time range.

        Returns:
            A DataFrame of all matching rows from the feature source.

        Raises:
            FeatureStoreError: If the database query fails.
        """
        source_query = feature_view.source.query
        timestamp_field = feature_view.source.timestamp_field

        logger.info(
            "Fetching feature range for '%s' from %s to %s",
            feature_view.name,
            start_time.isoformat(),
            end_time.isoformat(),
        )

        range_query = text(f"""
            SELECT *
            FROM ({source_query}) AS src
            WHERE src.{timestamp_field} >= :start_time
              AND src.{timestamp_field} <= :end_time
            ORDER BY src.{timestamp_field}
        """)

        try:
            with self._engine.connect() as conn:
                result_df = pd.read_sql(
                    range_query,
                    conn,
                    params={
                        "start_time": start_time,
                        "end_time": end_time,
                    },
                )

            logger.info(
                "Feature range query returned %d rows for '%s'",
                len(result_df),
                feature_view.name,
            )
            return result_df

        except FeatureStoreError:
            raise
        except Exception as exc:
            raise FeatureStoreError(
                f"Failed to retrieve feature range for "
                f"'{feature_view.name}': {exc}"
            ) from exc
