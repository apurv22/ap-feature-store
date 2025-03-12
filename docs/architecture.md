# Architecture

## Overview

ap-feature-store is a lightweight, self-hosted ML feature store designed around four core components:

```
+-------------------+     +-------------------+     +-------------------+
|   Feature         |     |   Offline Store    |     |   Online Store    |
|   Registry        |     |   (Postgres)       |     |   (Redis)         |
|   (Postgres)      |     |                   |     |                   |
|                   |     |  Historical        |     |  Low-latency      |
|  FeatureView &    |     |  point-in-time     |     |  feature serving  |
|  Entity metadata  |     |  correct queries   |     |  via msgpack      |
+--------+----------+     +--------+----------+     +--------+----------+
         |                          |                          |
         +------------+-------------+-----------+--------------+
                      |                         |
              +-------+--------+       +--------+--------+
              | Materialization |       |   REST API      |
              | Engine         |       |   (FastAPI)     |
              |                |       |                 |
              | Batch &        |       | /features/online|
              | Incremental    |       | /features/hist  |
              +-------+--------+       +--------+--------+
                      |                         |
              +-------+--------+       +--------+--------+
              | Snapshot Store |       |   CLI           |
              | (S3/Parquet)   |       |   (Click)       |
              +----------------+       +-----------------+
```

## Components

### Feature Registry

The registry is the metadata backbone. It stores:

- **FeatureView** definitions — name, entities, features (with dtypes), data source, TTL
- **Entity** definitions — name, join key, value type
- **Materialization jobs** — tracking batch/incremental runs
- **Feature lineage** — source tracking for audit

The registry enforces schema compatibility: adding features is allowed, but removing features or changing dtypes raises `SchemaIncompatibleError`.

### Offline Store (Postgres)

Provides **point-in-time correct** historical feature retrieval. Given an entity DataFrame with `(entity_id, event_timestamp)` rows, the offline store joins against the feature source to get the most recent feature values available *before* each event timestamp.

SQL pattern uses `DISTINCT ON` with descending timestamp ordering to efficiently pick the latest-before-event row per entity.

### Online Store (Redis)

Provides sub-millisecond feature lookups for model inference. Features are stored as msgpack-serialized dicts keyed by `feature:{view_name}:{entity_id}`. All batch operations use Redis pipelines for single-round-trip efficiency.

### Materialization Engine

Moves data from offline to online store:

- **BatchMaterializer** — materialize a time range in configurable chunk sizes
- **IncrementalMaterializer** — automatically picks up from the last successful job's end time

Both record job metadata in the registry for observability.

### Snapshot Store (S3)

Optional persistence layer that saves materialized DataFrames as Parquet files to S3 for reproducibility and disaster recovery.

### REST API (FastAPI)

HTTP serving layer for feature retrieval:

- `POST /features/online` — batch online feature lookup
- `POST /features/historical` — point-in-time historical retrieval
- `GET /feature-views` — list/inspect registered feature views
- `GET /materialization/jobs` — view materialization history

### CLI (Click)

Developer-facing CLI for managing the feature store:

- `feature-store apply` — register feature definitions from Python files
- `feature-store materialize` — run batch materialization
- `feature-store materialize-incremental` — run incremental materialization
- `feature-store serve` — start the REST API server
- `feature-store status` — view registry state
- `feature-store diff` — compare local definitions vs registry

## Data Flow

1. **Define** — Write `FeatureView` and `Entity` objects in Python files
2. **Register** — `feature-store apply` pushes definitions to the registry
3. **Materialize** — `feature-store materialize` reads from the offline store and writes to the online store
4. **Serve** — `feature-store serve` exposes features via REST API
5. **Consume** — ML models query `/features/online` at inference time
