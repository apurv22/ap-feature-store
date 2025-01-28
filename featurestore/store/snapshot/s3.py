"""S3-backed snapshot store for persisting feature data as Parquet files."""

import io
import logging
from datetime import datetime
from typing import Any

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError

from featurestore.exceptions import FeatureStoreError

logger = logging.getLogger(__name__)


class S3SnapshotStore:
    """Snapshot store that persists feature DataFrames as Parquet on S3.

    Snapshots are organized by feature view name and timestamp, enabling
    reproducible training datasets and disaster recovery of the online
    store.

    Args:
        bucket: The S3 bucket name.
        region: The AWS region for the bucket.
        aws_access_key_id: Optional AWS access key. If not provided, the
            default boto3 credential chain is used.
        aws_secret_access_key: Optional AWS secret key. If not provided,
            the default boto3 credential chain is used.
        endpoint_url: Optional custom S3 endpoint URL (useful for local
            testing with MinIO or LocalStack).
    """

    def __init__(
        self,
        bucket: str,
        region: str,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        endpoint_url: str | None = None,
    ) -> None:
        self._bucket = bucket
        self._region = region

        session_kwargs: dict[str, Any] = {"region_name": region}
        if aws_access_key_id and aws_secret_access_key:
            session_kwargs["aws_access_key_id"] = aws_access_key_id
            session_kwargs["aws_secret_access_key"] = aws_secret_access_key

        try:
            session = boto3.Session(**session_kwargs)
            client_kwargs: dict[str, Any] = {}
            if endpoint_url:
                client_kwargs["endpoint_url"] = endpoint_url
            self._s3_client = session.client("s3", **client_kwargs)
        except (BotoCoreError, ClientError) as exc:
            raise FeatureStoreError(
                f"Failed to initialize S3 client: {exc}"
            ) from exc

        logger.info(
            "S3SnapshotStore initialized with bucket '%s' in region '%s'",
            bucket,
            region,
        )

    @property
    def bucket(self) -> str:
        """Return the S3 bucket name."""
        return self._bucket

    def _build_key(self, feature_view: str, timestamp: datetime) -> str:
        """Build the S3 object key for a snapshot.

        Args:
            feature_view: Name of the feature view.
            timestamp: The snapshot timestamp.

        Returns:
            S3 object key in the format
            ``snapshots/{feature_view}/{YYYYMMDD_HHMMSS}.parquet``.
        """
        ts_str = timestamp.strftime("%Y%m%d_%H%M%S")
        return f"snapshots/{feature_view}/{ts_str}.parquet"

    def save_snapshot(
        self,
        feature_view: str,
        df: pd.DataFrame,
        timestamp: datetime,
    ) -> str:
        """Save a DataFrame as a Parquet snapshot to S3.

        Args:
            feature_view: Name of the feature view being snapshot.
            df: The DataFrame to persist.
            timestamp: The timestamp to associate with this snapshot,
                used to construct the S3 key.

        Returns:
            The S3 key where the snapshot was stored.

        Raises:
            FeatureStoreError: If the upload fails.
        """
        key = self._build_key(feature_view, timestamp)

        logger.info(
            "Saving snapshot for '%s' (%d rows) to s3://%s/%s",
            feature_view,
            len(df),
            self._bucket,
            key,
        )

        try:
            buffer = io.BytesIO()
            df.to_parquet(buffer, index=False, engine="pyarrow")
            buffer.seek(0)

            self._s3_client.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=buffer.getvalue(),
            )
        except (BotoCoreError, ClientError) as exc:
            raise FeatureStoreError(
                f"Failed to save snapshot to s3://{self._bucket}/{key}: {exc}"
            ) from exc
        except Exception as exc:
            raise FeatureStoreError(
                f"Failed to serialize and upload snapshot for "
                f"'{feature_view}': {exc}"
            ) from exc

        logger.info("Snapshot saved successfully: s3://%s/%s", self._bucket, key)
        return key

    def load_snapshot(self, key: str) -> pd.DataFrame:
        """Load a Parquet snapshot from S3.

        Args:
            key: The S3 object key of the snapshot to load.

        Returns:
            A DataFrame with the snapshot data.

        Raises:
            FeatureStoreError: If the download or deserialization fails.
        """
        logger.info("Loading snapshot from s3://%s/%s", self._bucket, key)

        try:
            response = self._s3_client.get_object(
                Bucket=self._bucket,
                Key=key,
            )
            body = response["Body"].read()
            buffer = io.BytesIO(body)
            df = pd.read_parquet(buffer, engine="pyarrow")
        except (BotoCoreError, ClientError) as exc:
            raise FeatureStoreError(
                f"Failed to load snapshot from s3://{self._bucket}/{key}: {exc}"
            ) from exc
        except Exception as exc:
            raise FeatureStoreError(
                f"Failed to deserialize snapshot from "
                f"s3://{self._bucket}/{key}: {exc}"
            ) from exc

        logger.info(
            "Snapshot loaded: %d rows from s3://%s/%s",
            len(df),
            self._bucket,
            key,
        )
        return df

    def list_snapshots(self, feature_view: str) -> list[str]:
        """List all snapshot keys for a given feature view.

        Args:
            feature_view: Name of the feature view whose snapshots
                to list.

        Returns:
            A list of S3 object keys for all snapshots of this feature
            view, sorted chronologically by key name.

        Raises:
            FeatureStoreError: If the S3 list operation fails.
        """
        prefix = f"snapshots/{feature_view}/"

        logger.debug(
            "Listing snapshots for '%s' with prefix '%s'",
            feature_view,
            prefix,
        )

        try:
            keys: list[str] = []
            paginator = self._s3_client.get_paginator("list_objects_v2")

            for page in paginator.paginate(
                Bucket=self._bucket, Prefix=prefix
            ):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    if key.endswith(".parquet"):
                        keys.append(key)

            keys.sort()
        except (BotoCoreError, ClientError) as exc:
            raise FeatureStoreError(
                f"Failed to list snapshots for '{feature_view}' in bucket "
                f"'{self._bucket}': {exc}"
            ) from exc

        logger.debug(
            "Found %d snapshots for '%s'", len(keys), feature_view
        )
        return keys
