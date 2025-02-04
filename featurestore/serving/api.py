"""FastAPI REST API for feature serving.

Provides endpoints for online and historical feature retrieval, feature view
management, and materialization job monitoring.
"""

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from featurestore.config import Settings, get_settings
from featurestore.exceptions import FeatureStoreError, FeatureViewNotFound
from featurestore.registry.registry import FeatureRegistry
from featurestore.store.offline.postgres import PostgresOfflineStore
from featurestore.store.online.redis_store import RedisOnlineStore
from featurestore.types import FeatureView

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class OnlineFeaturesRequest(BaseModel):
    """Request body for online feature retrieval."""

    feature_view: str
    entity_ids: list[str]
    features: list[str]


class OnlineFeaturesResponse(BaseModel):
    """Response body for online feature retrieval.

    ``results`` maps each entity_id to a dictionary of feature name-value pairs.
    """

    results: dict[str, dict[str, Any]]


class HistoricalFeaturesRequest(BaseModel):
    """Request body for historical (point-in-time) feature retrieval."""

    feature_view: str
    entity_df: list[dict[str, Any]]
    features: list[str]


class HistoricalFeaturesResponse(BaseModel):
    """Response body for historical feature retrieval.

    ``results`` contains one dictionary per entity row with the requested
    feature columns appended.
    """

    results: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------


def _register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers for custom exceptions."""

    @app.exception_handler(FeatureViewNotFound)
    async def _feature_view_not_found_handler(
        request: Request, exc: FeatureViewNotFound
    ) -> JSONResponse:
        logger.warning("Feature view not found: %s", exc.name)
        return JSONResponse(
            status_code=404,
            content={"detail": str(exc)},
        )

    @app.exception_handler(FeatureStoreError)
    async def _feature_store_error_handler(
        request: Request, exc: FeatureStoreError
    ) -> JSONResponse:
        logger.error("Feature store error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": str(exc)},
        )


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize and tear down shared resources.

    On startup the function creates a :class:`FeatureRegistry`,
    :class:`PostgresOfflineStore`, and :class:`RedisOnlineStore` from the
    application settings and stores them on ``app.state``.
    """
    settings: Settings = app.state.settings
    logger.info("Starting feature store serving layer")

    registry = FeatureRegistry(settings.postgres_url)
    offline_store = PostgresOfflineStore(settings.postgres_url)
    online_store = RedisOnlineStore(settings.redis_url)

    app.state.registry = registry
    app.state.offline_store = offline_store
    app.state.online_store = online_store

    logger.info("Feature store serving layer initialised")
    yield

    # Shutdown -- release resources if the stores expose a close method.
    logger.info("Shutting down feature store serving layer")
    if hasattr(online_store, "close"):
        online_store.close()  # type: ignore[attr-defined]
    if hasattr(offline_store, "close"):
        offline_store.close()  # type: ignore[attr-defined]
    if hasattr(registry, "close"):
        registry.close()  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        settings: Optional :class:`Settings` instance.  When *None* the
            settings are loaded from environment variables via
            :func:`get_settings`.

    Returns:
        A fully configured :class:`FastAPI` application ready to serve
        requests.
    """
    if settings is None:
        settings = get_settings()

    app = FastAPI(
        title="ap-feature-store",
        description="Lightweight self-hosted ML feature store serving API",
        version="0.1.0",
        lifespan=_lifespan,
    )

    # Stash settings so the lifespan can read them.
    app.state.settings = settings

    _register_exception_handlers(app)
    _register_routes(app)

    return app


# ---------------------------------------------------------------------------
# Route registration
# ---------------------------------------------------------------------------


def _register_routes(app: FastAPI) -> None:  # noqa: C901
    """Register all API route handlers on the given application."""

    # -- Health ----------------------------------------------------------

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        """Return a simple health-check response."""
        return {"status": "healthy"}

    # -- Online features -------------------------------------------------

    @app.post(
        "/features/online",
        response_model=OnlineFeaturesResponse,
        tags=["features"],
    )
    async def get_online_features(
        request: Request, body: OnlineFeaturesRequest
    ) -> OnlineFeaturesResponse:
        """Retrieve the latest feature values from the online store.

        Looks up the requested feature view in the registry to validate it
        exists, then reads feature values for the provided entity IDs from
        the online store.

        Args:
            request: The incoming HTTP request (used to access ``app.state``).
            body: The parsed request payload.

        Returns:
            An :class:`OnlineFeaturesResponse` mapping each entity ID to its
            feature values.
        """
        registry: FeatureRegistry = request.app.state.registry
        online_store: RedisOnlineStore = request.app.state.online_store

        logger.info(
            "Online feature request: view=%s, entities=%d, features=%s",
            body.feature_view,
            len(body.entity_ids),
            body.features,
        )

        # Validate the feature view exists -- raises FeatureViewNotFound if not.
        registry.get_feature_view(body.feature_view)

        results = online_store.read_online_features(
            feature_view=body.feature_view,
            entity_ids=body.entity_ids,
            features=body.features,
        )

        return OnlineFeaturesResponse(results=results)

    # -- Historical features ---------------------------------------------

    @app.post(
        "/features/historical",
        response_model=HistoricalFeaturesResponse,
        tags=["features"],
    )
    async def get_historical_features(
        request: Request, body: HistoricalFeaturesRequest
    ) -> HistoricalFeaturesResponse:
        """Retrieve point-in-time correct historical features.

        Converts the incoming entity rows into a pandas DataFrame and
        delegates to the offline store for the temporal join.

        Args:
            request: The incoming HTTP request.
            body: The parsed request payload containing the entity rows.

        Returns:
            A :class:`HistoricalFeaturesResponse` with the joined feature data.
        """
        registry: FeatureRegistry = request.app.state.registry
        offline_store: PostgresOfflineStore = request.app.state.offline_store

        logger.info(
            "Historical feature request: view=%s, rows=%d, features=%s",
            body.feature_view,
            len(body.entity_df),
            body.features,
        )

        # Validate and fetch the feature view definition.
        feature_view: FeatureView = registry.get_feature_view(body.feature_view)

        entity_df = pd.DataFrame(body.entity_df)

        result_df = offline_store.get_historical_features(
            entity_df=entity_df,
            feature_view=feature_view,
            features=body.features,
        )

        # Convert the DataFrame to a list of dicts for the JSON response.
        # ``pd.Timestamp`` and other non-JSON-native types are coerced to
        # strings so the response serialises cleanly.
        results = result_df.where(result_df.notna(), None).to_dict(orient="records")

        return HistoricalFeaturesResponse(results=results)

    # -- Feature views ---------------------------------------------------

    @app.get("/feature-views", tags=["registry"])
    async def list_feature_views(request: Request) -> list[dict[str, Any]]:
        """List all registered feature views.

        Returns:
            A JSON array of feature view definitions.
        """
        registry: FeatureRegistry = request.app.state.registry

        logger.debug("Listing all feature views")
        views: list[FeatureView] = registry.list_feature_views()

        return [fv.model_dump() for fv in views]

    @app.get("/feature-views/{name}", tags=["registry"])
    async def get_feature_view(
        request: Request, name: str
    ) -> dict[str, Any]:
        """Get a single feature view by name.

        Args:
            request: The incoming HTTP request.
            name: The name of the feature view.

        Returns:
            The feature view definition as JSON.

        Raises:
            HTTPException: 404 if the feature view does not exist.
        """
        registry: FeatureRegistry = request.app.state.registry

        logger.debug("Fetching feature view: %s", name)
        try:
            fv: FeatureView = registry.get_feature_view(name)
        except FeatureViewNotFound:
            raise HTTPException(status_code=404, detail=f"Feature view '{name}' not found")

        return fv.model_dump()

    # -- Materialization jobs --------------------------------------------

    @app.get("/materialization/jobs", tags=["materialization"])
    async def list_materialization_jobs(request: Request) -> list[dict[str, Any]]:
        """List all materialization jobs.

        Returns:
            A JSON array of materialization job records.
        """
        registry: FeatureRegistry = request.app.state.registry

        logger.debug("Listing materialization jobs")
        jobs = registry.list_materialization_jobs()

        return [
            {
                "id": job.id,
                "feature_view": job.feature_view,
                "start_time": job.start_time.isoformat(),
                "end_time": job.end_time.isoformat(),
                "status": job.status,
                "rows_written": job.rows_written,
                "created_at": job.created_at.isoformat(),
            }
            for job in jobs
        ]


# ---------------------------------------------------------------------------
# Module-level app instance for uvicorn / CLI usage
# ---------------------------------------------------------------------------

app = create_app()
