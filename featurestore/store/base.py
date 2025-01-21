"""Abstract base classes for offline and online feature stores."""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import pandas as pd

from featurestore.types import FeatureView


class OfflineStore(ABC):
    """Abstract base class for offline feature stores.

    An offline store provides access to historical feature data for training
    and batch scoring. Implementations must support point-in-time correct
    joins and time-range queries.
    """

    @abstractmethod
    def get_historical_features(
        self,
        entity_df: pd.DataFrame,
        feature_view: FeatureView,
        features: list[str],
    ) -> pd.DataFrame:
        """Retrieve point-in-time correct historical features.

        Performs a temporal join between the entity DataFrame and the feature
        source, ensuring that only feature values available before each
        entity row's event_timestamp are returned.

        Args:
            entity_df: DataFrame with columns for join keys and
                ``event_timestamp``. Each row represents a point in time
                at which feature values are requested.
            feature_view: The feature view definition describing the data
                source, join keys, and timestamp fields.
            features: List of feature names to retrieve from the feature view.

        Returns:
            A DataFrame containing the entity columns plus the requested
            feature columns, with one row per entity row.

        Raises:
            FeatureStoreError: If the query fails or the feature view
                configuration is invalid.
        """
        ...

    @abstractmethod
    def get_feature_range(
        self,
        feature_view: FeatureView,
        start_time: datetime,
        end_time: datetime,
    ) -> pd.DataFrame:
        """Retrieve all feature rows within a time range.

        Returns raw feature data from the source table filtered to the
        given time window. Primarily used by the materialization pipeline
        to read batches of features for writing to the online store.

        Args:
            feature_view: The feature view definition describing the data
                source and timestamp field.
            start_time: Inclusive lower bound of the time range.
            end_time: Inclusive upper bound of the time range.

        Returns:
            A DataFrame containing all columns from the feature source
            that fall within the specified time range.

        Raises:
            FeatureStoreError: If the query fails.
        """
        ...


class OnlineStore(ABC):
    """Abstract base class for online feature stores.

    An online store provides low-latency read and write access to the
    most recent feature values, typically used for real-time inference.
    """

    @abstractmethod
    def read_online_features(
        self,
        feature_view: str,
        entity_ids: list[str],
        features: list[str],
    ) -> dict[str, dict[str, Any]]:
        """Read feature values for a batch of entities.

        Args:
            feature_view: Name of the feature view to read from.
            entity_ids: List of entity identifiers to look up.
            features: List of feature names to return for each entity.

        Returns:
            A dictionary mapping each entity_id to a dictionary of
            feature name-value pairs. Entities not found in the store
            are returned with an empty dict.

        Raises:
            FeatureStoreError: If the read operation fails.
        """
        ...

    @abstractmethod
    def write_online_features(
        self,
        feature_view: str,
        entity_id: str,
        features: dict[str, Any],
        ttl_seconds: int,
    ) -> None:
        """Write feature values for a single entity.

        Args:
            feature_view: Name of the feature view to write to.
            entity_id: The entity identifier.
            features: Dictionary of feature name-value pairs to store.
            ttl_seconds: Time-to-live in seconds after which the entry
                expires automatically.

        Raises:
            FeatureStoreError: If the write operation fails.
        """
        ...

    @abstractmethod
    def write_online_features_batch(
        self,
        feature_view: str,
        data: list[dict[str, Any]],
        join_key: str,
        ttl_seconds: int,
    ) -> None:
        """Write feature values for a batch of entities.

        Args:
            feature_view: Name of the feature view to write to.
            data: List of dictionaries, each containing the join key and
                feature values for one entity.
            join_key: The column name in each dict that holds the entity
                identifier.
            ttl_seconds: Time-to-live in seconds after which each entry
                expires automatically.

        Raises:
            FeatureStoreError: If the write operation fails.
        """
        ...
