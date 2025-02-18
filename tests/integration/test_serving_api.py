"""Integration tests for the FastAPI serving API.

These tests use httpx.AsyncClient with the FastAPI TestClient pattern to
exercise the API endpoints. Integration tests that need real Postgres and
Redis are marked with ``pytest.mark.integration``.
"""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from featurestore.config import Settings
from featurestore.exceptions import FeatureViewNotFound
from featurestore.serving.api import create_app
from featurestore.types import (
    DataSource,
    FeatureDefinition,
    FeatureDtype,
    FeatureView,
)

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_app() -> TestClient:
    """Create a FastAPI TestClient with mocked dependencies.

    This avoids needing real Postgres/Redis for API-level tests. The
    registry, offline_store, and online_store are replaced with MagicMock
    objects on ``app.state``.
    """
    settings = Settings(
        postgres_url="postgresql://fake:fake@localhost:5432/fake",
        redis_url="redis://localhost:6379/0",
    )
    app = create_app(settings=settings)

    # Override lifespan-managed state with mocks.
    mock_registry = MagicMock()
    mock_offline_store = MagicMock()
    mock_online_store = MagicMock()

    app.state.registry = mock_registry
    app.state.offline_store = mock_offline_store
    app.state.online_store = mock_online_store

    # Use the test client without running lifespan (dependencies are mocked).
    client = TestClient(app, raise_server_exceptions=False)

    # Attach mocks so tests can configure them.
    client.mock_registry = mock_registry  # type: ignore[attr-defined]
    client.mock_offline_store = mock_offline_store  # type: ignore[attr-defined]
    client.mock_online_store = mock_online_store  # type: ignore[attr-defined]

    return client


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    """Tests for the GET /health endpoint."""

    def test_health_returns_200(self, mock_app: TestClient) -> None:
        """The health endpoint should return 200 with status healthy."""
        response = mock_app.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"


# ---------------------------------------------------------------------------
# Feature view endpoints
# ---------------------------------------------------------------------------


class TestFeatureViewEndpoints:
    """Tests for the GET /feature-views and GET /feature-views/{name} endpoints."""

    def test_list_feature_views_returns_list(
        self, mock_app: TestClient
    ) -> None:
        """GET /feature-views should return a JSON array."""
        fv = FeatureView(
            name="test_view",
            entities=["user"],
            features=[
                FeatureDefinition(name="age", dtype=FeatureDtype.INT64),
            ],
            source=DataSource(
                name="src", query="SELECT 1", timestamp_field="ts"
            ),
        )
        mock_app.mock_registry.list_feature_views.return_value = [fv]  # type: ignore[attr-defined]

        response = mock_app.get("/feature-views")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["name"] == "test_view"

    def test_list_feature_views_empty(self, mock_app: TestClient) -> None:
        """GET /feature-views should return empty array when no views exist."""
        mock_app.mock_registry.list_feature_views.return_value = []  # type: ignore[attr-defined]

        response = mock_app.get("/feature-views")
        assert response.status_code == 200
        assert response.json() == []

    def test_get_feature_view_by_name(self, mock_app: TestClient) -> None:
        """GET /feature-views/{name} should return the feature view."""
        fv = FeatureView(
            name="user_features",
            entities=["user"],
            features=[
                FeatureDefinition(name="age", dtype=FeatureDtype.INT64),
            ],
            source=DataSource(
                name="src", query="SELECT 1", timestamp_field="ts"
            ),
        )
        mock_app.mock_registry.get_feature_view.return_value = fv  # type: ignore[attr-defined]

        response = mock_app.get("/feature-views/user_features")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "user_features"

    def test_get_feature_view_not_found(self, mock_app: TestClient) -> None:
        """GET /feature-views/{name} should return 404 for missing views."""
        mock_app.mock_registry.get_feature_view.side_effect = FeatureViewNotFound(  # type: ignore[attr-defined]
            "missing_view"
        )

        response = mock_app.get("/feature-views/missing_view")
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# Online features endpoint
# ---------------------------------------------------------------------------


class TestOnlineFeaturesEndpoint:
    """Tests for the POST /features/online endpoint."""

    def test_returns_features(self, mock_app: TestClient) -> None:
        """POST /features/online should return feature values for entities."""
        fv = FeatureView(
            name="user_features",
            entities=["user"],
            features=[
                FeatureDefinition(name="age", dtype=FeatureDtype.INT64),
                FeatureDefinition(name="balance", dtype=FeatureDtype.FLOAT64),
            ],
            source=DataSource(
                name="src", query="SELECT 1", timestamp_field="ts"
            ),
        )
        mock_app.mock_registry.get_feature_view.return_value = fv  # type: ignore[attr-defined]
        mock_app.mock_online_store.read_online_features.return_value = {  # type: ignore[attr-defined]
            "u1": {"age": 25, "balance": 100.0},
            "u2": {"age": 30, "balance": 200.0},
        }

        response = mock_app.post(
            "/features/online",
            json={
                "feature_view": "user_features",
                "entity_ids": ["u1", "u2"],
                "features": ["age", "balance"],
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert data["results"]["u1"]["age"] == 25
        assert data["results"]["u2"]["balance"] == 200.0

    def test_online_features_view_not_found(
        self, mock_app: TestClient
    ) -> None:
        """POST /features/online should return 404 if the view doesn't exist."""
        mock_app.mock_registry.get_feature_view.side_effect = FeatureViewNotFound(  # type: ignore[attr-defined]
            "nonexistent"
        )

        response = mock_app.post(
            "/features/online",
            json={
                "feature_view": "nonexistent",
                "entity_ids": ["u1"],
                "features": ["age"],
            },
        )

        assert response.status_code == 404

    def test_online_features_empty_entities(
        self, mock_app: TestClient
    ) -> None:
        """POST /features/online with empty entity_ids should return empty results."""
        fv = FeatureView(
            name="user_features",
            entities=["user"],
            features=[
                FeatureDefinition(name="age", dtype=FeatureDtype.INT64),
            ],
            source=DataSource(
                name="src", query="SELECT 1", timestamp_field="ts"
            ),
        )
        mock_app.mock_registry.get_feature_view.return_value = fv  # type: ignore[attr-defined]
        mock_app.mock_online_store.read_online_features.return_value = {}  # type: ignore[attr-defined]

        response = mock_app.post(
            "/features/online",
            json={
                "feature_view": "user_features",
                "entity_ids": [],
                "features": ["age"],
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["results"] == {}

    def test_online_features_invalid_request_body(
        self, mock_app: TestClient
    ) -> None:
        """POST /features/online with missing fields should return 422."""
        response = mock_app.post(
            "/features/online",
            json={"feature_view": "user_features"},
            # missing entity_ids and features
        )
        assert response.status_code == 422
