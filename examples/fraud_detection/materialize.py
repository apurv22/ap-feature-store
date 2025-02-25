"""Example: materialize fraud detection features."""

from datetime import datetime, timedelta

from featurestore.config import get_settings
from featurestore.materialization.incremental import IncrementalMaterializer
from featurestore.materialization.materializer import BatchMaterializer
from featurestore.registry.registry import FeatureRegistry
from featurestore.store.offline.postgres import PostgresOfflineStore
from featurestore.store.online.redis_store import RedisOnlineStore


def main() -> None:
    """Run materialization for fraud detection feature views."""
    settings = get_settings()

    registry = FeatureRegistry(settings.postgres_url)
    offline_store = PostgresOfflineStore(settings.postgres_url)
    online_store = RedisOnlineStore(settings.redis_url)

    # Batch materialization for a specific time range
    batch_materializer = BatchMaterializer(
        registry=registry,
        offline_store=offline_store,
        online_store=online_store,
    )

    end_time = datetime.utcnow()
    start_time = end_time - timedelta(days=7)

    print("Running batch materialization for user_transaction_features...")
    rows = batch_materializer.materialize(
        feature_view_name="user_transaction_features",
        start_time=start_time,
        end_time=end_time,
        batch_size=5000,
    )
    print(f"  Materialized {rows} rows")

    # Incremental materialization (picks up from last run)
    incremental_materializer = IncrementalMaterializer(
        registry=registry,
        offline_store=offline_store,
        online_store=online_store,
    )

    print("Running incremental materialization for user_profile_features...")
    rows = incremental_materializer.materialize_incremental(
        feature_view_name="user_profile_features",
    )
    print(f"  Materialized {rows} rows")


if __name__ == "__main__":
    main()
