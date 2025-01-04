"""Custom exceptions for the feature store."""


class FeatureStoreError(Exception):
    """Base exception for all feature store errors."""


class FeatureViewNotFound(FeatureStoreError):
    """Raised when a requested feature view does not exist in the registry."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"Feature view '{name}' not found")


class MaterializationError(FeatureStoreError):
    """Raised when a materialization job fails."""


class SchemaIncompatibleError(FeatureStoreError):
    """Raised when a feature view update introduces breaking schema changes."""

    def __init__(self, feature_view: str, details: str) -> None:
        self.feature_view = feature_view
        self.details = details
        super().__init__(
            f"Incompatible schema change for '{feature_view}': {details}"
        )
