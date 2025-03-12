# ap-feature-store

A lightweight, self-hosted ML feature store built as a Python library with a CLI and REST serving layer.

## Features

- **Feature Registry** — Postgres-backed metadata store for FeatureView and Entity definitions with schema compatibility enforcement
- **Offline Store** — Point-in-time correct historical feature retrieval from Postgres
- **Online Store** — Sub-millisecond feature serving via Redis with msgpack serialization and pipeline batching
- **Batch Materialization** — Configurable offline-to-online data movement with chunked processing
- **Incremental Materialization** — Automatic watermark-based incremental updates
- **REST API** — FastAPI-based feature serving with online and historical endpoints
- **CLI** — Full-featured Click CLI for apply, materialize, serve, status, and diff operations
- **S3 Snapshots** — Optional Parquet snapshot persistence to S3

## Tech Stack

- Python 3.11+, FastAPI, SQLAlchemy 2.0, Alembic, Pydantic v2
- PostgreSQL 15 (offline store + registry)
- Redis 7.2 (online store)
- S3 (snapshot store)
- Click + Rich (CLI)

## Quickstart

### 1. Install dependencies

```bash
uv sync
```

### 2. Start infrastructure

```bash
docker-compose up -d
```

### 3. Define features

Create a Python file with your feature definitions:

```python
from featurestore.types import (
    DataSource, Entity, FeatureDefinition, FeatureDtype, FeatureView,
)

user = Entity(name="user", join_key="user_id")

user_features = FeatureView(
    name="user_features",
    entities=["user"],
    features=[
        FeatureDefinition(name="age", dtype=FeatureDtype.INT64),
        FeatureDefinition(name="balance", dtype=FeatureDtype.FLOAT64),
    ],
    source=DataSource(
        name="users",
        query="SELECT * FROM users",
        timestamp_field="event_timestamp",
    ),
)
```

### 4. Apply definitions to the registry

```bash
uv run feature-store apply path/to/definitions/
```

### 5. Materialize features

```bash
# Batch
uv run feature-store materialize user_features \
    --start 2024-01-01T00:00:00 \
    --end 2024-01-08T00:00:00

# Incremental
uv run feature-store materialize-incremental user_features
```

### 6. Serve features

```bash
uv run feature-store serve
```

### 7. Query features

```bash
curl -X POST http://localhost:8000/features/online \
    -H "Content-Type: application/json" \
    -d '{
        "feature_view": "user_features",
        "entity_ids": ["user_001"],
        "features": ["age", "balance"]
    }'
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `feature-store apply <path>` | Register feature definitions from Python files |
| `feature-store materialize <view> --start <ts> --end <ts>` | Run batch materialization |
| `feature-store materialize-incremental <view>` | Run incremental materialization |
| `feature-store serve` | Start the REST API server |
| `feature-store status` | Display registry state as Rich tables |
| `feature-store diff <path>` | Compare local definitions vs registry |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/features/online` | Batch online feature lookup |
| POST | `/features/historical` | Point-in-time historical retrieval |
| GET | `/feature-views` | List all feature views |
| GET | `/feature-views/{name}` | Get a specific feature view |
| GET | `/materialization/jobs` | List materialization jobs |
| GET | `/health` | Health check |

## Architecture

See [docs/architecture.md](docs/architecture.md) for a detailed architecture overview.

## Example: Fraud Detection

See [examples/fraud_detection/](examples/fraud_detection/) for a complete fraud detection use case demonstrating feature definitions, materialization, and serving.

## Configuration

Configuration is loaded from environment variables (or a `.env` file). See [.env.example](.env.example) for available settings.

## Development

```bash
# Install dev dependencies
uv sync

# Run linting
uv run ruff check featurestore/ tests/

# Run tests
uv run pytest tests/

# Run unit tests only
uv run pytest tests/unit/
```

## License

MIT
