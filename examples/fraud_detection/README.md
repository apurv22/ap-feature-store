# Fraud Detection Example

This example demonstrates how to use `ap-feature-store` for a fraud detection use case.

## Feature Views

- **user_transaction_features** — 7-day rolling aggregates per user (transaction count, average/max amount, unique merchants)
- **user_profile_features** — Static user profile data (account age, verification status, country)

## Usage

### 1. Start infrastructure

```bash
docker-compose up -d
```

### 2. Apply feature definitions

```bash
uv run feature-store apply examples/fraud_detection/
```

### 3. Materialize features

```bash
# Batch: materialize a specific time range
uv run feature-store materialize user_transaction_features \
    --start 2024-01-01T00:00:00 \
    --end 2024-01-08T00:00:00

# Incremental: pick up from last run
uv run feature-store materialize-incremental user_transaction_features
```

### 4. Serve features

```bash
uv run feature-store serve
```

### 5. Query features

```bash
curl -X POST http://localhost:8000/features/online \
    -H "Content-Type: application/json" \
    -d '{
        "feature_view": "user_transaction_features",
        "entity_ids": ["user_001", "user_002"],
        "features": ["transaction_count_7d", "avg_transaction_amount_7d"]
    }'
```
