"""Fraud detection feature definitions example."""

from featurestore.types import (
    DataSource,
    Entity,
    FeatureDefinition,
    FeatureDtype,
    FeatureView,
)

# Entities
user = Entity(
    name="user",
    description="A platform user",
    join_key="user_id",
    value_type=FeatureDtype.STRING,
)

transaction = Entity(
    name="transaction",
    description="A financial transaction",
    join_key="transaction_id",
    value_type=FeatureDtype.STRING,
)

# Feature Views
user_transaction_features = FeatureView(
    name="user_transaction_features",
    entities=["user"],
    features=[
        FeatureDefinition(
            name="transaction_count_7d",
            dtype=FeatureDtype.INT64,
            description="Number of transactions in the last 7 days",
        ),
        FeatureDefinition(
            name="avg_transaction_amount_7d",
            dtype=FeatureDtype.FLOAT64,
            description="Average transaction amount in the last 7 days",
        ),
        FeatureDefinition(
            name="max_transaction_amount_7d",
            dtype=FeatureDtype.FLOAT64,
            description="Maximum transaction amount in the last 7 days",
        ),
        FeatureDefinition(
            name="unique_merchants_7d",
            dtype=FeatureDtype.INT64,
            description="Number of unique merchants in the last 7 days",
        ),
    ],
    source=DataSource(
        name="user_transactions_7d",
        query="""
            SELECT
                user_id,
                COUNT(*) AS transaction_count_7d,
                AVG(amount) AS avg_transaction_amount_7d,
                MAX(amount) AS max_transaction_amount_7d,
                COUNT(DISTINCT merchant_id) AS unique_merchants_7d,
                event_timestamp
            FROM transactions
            WHERE event_timestamp >= NOW() - INTERVAL '7 days'
            GROUP BY user_id, event_timestamp
        """,
        timestamp_field="event_timestamp",
    ),
    ttl_seconds=3600,
    owner="fraud-team",
    description="User transaction aggregates over 7-day windows",
    tags={"team": "fraud", "tier": "critical"},
)

user_profile_features = FeatureView(
    name="user_profile_features",
    entities=["user"],
    features=[
        FeatureDefinition(
            name="account_age_days",
            dtype=FeatureDtype.INT64,
            description="Days since account creation",
        ),
        FeatureDefinition(
            name="is_verified",
            dtype=FeatureDtype.BOOL,
            description="Whether the user has completed verification",
        ),
        FeatureDefinition(
            name="country",
            dtype=FeatureDtype.STRING,
            description="User's registered country",
        ),
    ],
    source=DataSource(
        name="user_profiles",
        query="SELECT user_id, account_age_days, is_verified, country, updated_at AS event_timestamp FROM user_profiles",
        timestamp_field="event_timestamp",
    ),
    ttl_seconds=86400,
    owner="fraud-team",
    description="Static user profile features",
    tags={"team": "fraud", "tier": "standard"},
)
