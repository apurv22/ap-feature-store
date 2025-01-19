"""Feature registry for managing feature view and entity definitions.

The registry is backed by PostgreSQL and provides methods to create, update,
and query feature views, entities, materialization jobs, and lineage records.
"""

import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from featurestore.exceptions import (
    FeatureStoreError,
    FeatureViewNotFound,
    SchemaIncompatibleError,
)
from featurestore.registry.models import (
    Base,
    EntityModel,
    FeatureLineageModel,
    FeatureViewModel,
    MaterializationJobModel,
)
from featurestore.types import Entity, FeatureView, MaterializationJob

logger = logging.getLogger(__name__)


class FeatureRegistry:
    """Central registry for feature view and entity definitions.

    The registry stores all metadata in PostgreSQL and provides transactional
    upsert semantics with schema compatibility checks for feature view updates.

    Args:
        engine: A SQLAlchemy ``Engine`` instance. If not provided, one is
            created from ``postgres_url``.
        postgres_url: Database connection URL. Ignored when ``engine`` is given.
    """

    def __init__(
        self,
        engine: Engine | None = None,
        postgres_url: str = "postgresql://featurestore:featurestore@localhost:5432/featurestore",
    ) -> None:
        if engine is not None:
            self._engine = engine
        else:
            self._engine = create_engine(postgres_url, pool_pre_ping=True)
        self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False)
        logger.info("FeatureRegistry initialized with engine %s", self._engine.url)

    @contextmanager
    def _session(self) -> Generator[Session, None, None]:
        """Provide a transactional session scope.

        Yields:
            A SQLAlchemy ``Session`` that is committed on success and rolled
            back on failure.
        """
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error("Database error: %s", exc)
            raise FeatureStoreError(f"Database error: {exc}") from exc
        finally:
            session.close()

    def create_tables(self) -> None:
        """Create all registry tables if they do not already exist.

        This is a convenience method for development and testing. In production,
        use Alembic migrations instead.
        """
        try:
            Base.metadata.create_all(self._engine)
            logger.info("Registry tables created (or already exist)")
        except SQLAlchemyError as exc:
            raise FeatureStoreError(f"Failed to create tables: {exc}") from exc

    # ------------------------------------------------------------------
    # Feature View operations
    # ------------------------------------------------------------------

    def apply_feature_view(self, fv: FeatureView) -> None:
        """Create or update a feature view in the registry.

        On update the method checks for breaking schema changes:

        * A feature whose ``dtype`` changed is a breaking change.
        * A feature that was removed is a breaking change.

        Adding new features or changing non-breaking fields (description, tags,
        owner, ttl, source, entities) is allowed.

        Args:
            fv: The ``FeatureView`` to apply.

        Raises:
            SchemaIncompatibleError: If the update contains breaking changes.
            FeatureStoreError: On any underlying database error.
        """
        with self._session() as session:
            existing = session.execute(
                select(FeatureViewModel).where(FeatureViewModel.name == fv.name)
            ).scalar_one_or_none()

            if existing is not None:
                self._check_schema_compatibility(fv, existing)
                existing.description = fv.description
                existing.owner = fv.owner
                existing.entities = [e for e in fv.entities]
                existing.features = [f.model_dump(mode="json") for f in fv.features]
                existing.source = fv.source.model_dump(mode="json")
                existing.ttl_seconds = fv.ttl_seconds
                existing.tags = dict(fv.tags)
                existing.updated_at = datetime.now(timezone.utc)
                logger.info("Updated feature view '%s'", fv.name)
            else:
                model = FeatureViewModel(
                    name=fv.name,
                    description=fv.description,
                    owner=fv.owner,
                    entities=[e for e in fv.entities],
                    features=[f.model_dump(mode="json") for f in fv.features],
                    source=fv.source.model_dump(mode="json"),
                    ttl_seconds=fv.ttl_seconds,
                    tags=dict(fv.tags),
                )
                session.add(model)
                logger.info("Created feature view '%s'", fv.name)

    @staticmethod
    def _check_schema_compatibility(
        new_fv: FeatureView, existing_model: FeatureViewModel
    ) -> None:
        """Validate that a feature view update does not introduce breaking changes.

        Args:
            new_fv: The incoming feature view definition.
            existing_model: The currently stored ``FeatureViewModel``.

        Raises:
            SchemaIncompatibleError: If dtype changed or features were removed.
        """
        existing_features: dict[str, str] = {
            f["name"]: f["dtype"] for f in existing_model.features
        }
        new_features: dict[str, str] = {
            f.name: f.dtype.value for f in new_fv.features
        }

        # Check for removed features
        removed = set(existing_features.keys()) - set(new_features.keys())
        if removed:
            raise SchemaIncompatibleError(
                new_fv.name,
                f"Features removed: {', '.join(sorted(removed))}",
            )

        # Check for dtype changes
        dtype_changes: list[str] = []
        for feat_name, old_dtype in existing_features.items():
            if feat_name in new_features and new_features[feat_name] != old_dtype:
                dtype_changes.append(
                    f"{feat_name}: {old_dtype} -> {new_features[feat_name]}"
                )
        if dtype_changes:
            raise SchemaIncompatibleError(
                new_fv.name,
                f"Feature dtype changed: {'; '.join(dtype_changes)}",
            )

    def get_feature_view(self, name: str) -> FeatureView:
        """Retrieve a feature view by name.

        Args:
            name: The unique name of the feature view.

        Returns:
            The ``FeatureView`` domain object.

        Raises:
            FeatureViewNotFound: If no feature view with the given name exists.
            FeatureStoreError: On any underlying database error.
        """
        with self._session() as session:
            model = session.execute(
                select(FeatureViewModel).where(FeatureViewModel.name == name)
            ).scalar_one_or_none()

            if model is None:
                raise FeatureViewNotFound(name)

            return self._model_to_feature_view(model)

    def list_feature_views(self) -> list[FeatureView]:
        """List all registered feature views.

        Returns:
            A list of ``FeatureView`` objects, ordered by name.

        Raises:
            FeatureStoreError: On any underlying database error.
        """
        with self._session() as session:
            models = (
                session.execute(
                    select(FeatureViewModel).order_by(FeatureViewModel.name)
                )
                .scalars()
                .all()
            )
            return [self._model_to_feature_view(m) for m in models]

    @staticmethod
    def _model_to_feature_view(model: FeatureViewModel) -> FeatureView:
        """Convert a ``FeatureViewModel`` ORM instance to a ``FeatureView`` domain object."""
        from featurestore.types import DataSource, FeatureDefinition

        return FeatureView(
            name=model.name,
            description=model.description,
            owner=model.owner,
            entities=list(model.entities),
            features=[FeatureDefinition(**f) for f in model.features],
            source=DataSource(**model.source),
            ttl_seconds=model.ttl_seconds,
            tags=dict(model.tags) if model.tags else {},
        )

    # ------------------------------------------------------------------
    # Entity operations
    # ------------------------------------------------------------------

    def apply_entity(self, entity: Entity) -> None:
        """Create or update an entity in the registry.

        Args:
            entity: The ``Entity`` to apply.

        Raises:
            FeatureStoreError: On any underlying database error.
        """
        with self._session() as session:
            existing = session.execute(
                select(EntityModel).where(EntityModel.name == entity.name)
            ).scalar_one_or_none()

            if existing is not None:
                existing.description = entity.description
                existing.join_key = entity.join_key
                existing.value_type = entity.value_type.value
                existing.updated_at = datetime.now(timezone.utc)
                logger.info("Updated entity '%s'", entity.name)
            else:
                model = EntityModel(
                    name=entity.name,
                    description=entity.description,
                    join_key=entity.join_key,
                    value_type=entity.value_type.value,
                )
                session.add(model)
                logger.info("Created entity '%s'", entity.name)

    # ------------------------------------------------------------------
    # Materialization job operations
    # ------------------------------------------------------------------

    def record_materialization(self, job: MaterializationJob) -> int:
        """Record a new materialization job.

        Args:
            job: The ``MaterializationJob`` to record.

        Returns:
            The database ID of the newly created job record.

        Raises:
            FeatureStoreError: On any underlying database error.
        """
        with self._session() as session:
            model = MaterializationJobModel(
                feature_view=job.feature_view,
                start_time=job.start_time,
                end_time=job.end_time,
                status=job.status,
                rows_written=job.rows_written,
            )
            session.add(model)
            session.flush()
            job_id = model.id
            logger.info(
                "Recorded materialization job %d for '%s'",
                job_id,
                job.feature_view,
            )
            return job_id

    def update_materialization_status(
        self, job_id: int, status: str, rows: int
    ) -> None:
        """Update the status and row count of an existing materialization job.

        Args:
            job_id: The database ID of the job to update.
            status: The new status string (e.g. ``"complete"``, ``"failed"``).
            rows: The number of rows written so far.

        Raises:
            FeatureStoreError: If the job is not found or a database error occurs.
        """
        with self._session() as session:
            model = session.get(MaterializationJobModel, job_id)
            if model is None:
                raise FeatureStoreError(f"Materialization job {job_id} not found")
            model.status = status
            model.rows_written = rows
            logger.info(
                "Updated materialization job %d: status=%s, rows=%d",
                job_id,
                status,
                rows,
            )

    def list_materialization_jobs(self) -> list[MaterializationJobModel]:
        """List all materialization jobs ordered by creation time descending.

        Returns:
            A list of ``MaterializationJobModel`` ORM instances.

        Raises:
            FeatureStoreError: On any underlying database error.
        """
        with self._session() as session:
            return (
                session.execute(
                    select(MaterializationJobModel).order_by(
                        MaterializationJobModel.created_at.desc()
                    )
                )
                .scalars()
                .all()
            )

    def get_last_successful_materialization(
        self, feature_view: str
    ) -> MaterializationJob | None:
        """Retrieve the most recent successful materialization job for a feature view.

        Args:
            feature_view: The name of the feature view.

        Returns:
            The most recent ``MaterializationJob`` with status ``"completed"``,
            or ``None`` if no successful job exists.

        Raises:
            FeatureStoreError: On any underlying database error.
        """
        with self._session() as session:
            model = session.execute(
                select(MaterializationJobModel)
                .where(
                    MaterializationJobModel.feature_view == feature_view,
                    MaterializationJobModel.status == "completed",
                )
                .order_by(MaterializationJobModel.end_time.desc())
                .limit(1)
            ).scalar_one_or_none()

            if model is None:
                return None

            return MaterializationJob(
                feature_view=model.feature_view,
                start_time=model.start_time,
                end_time=model.end_time,
                status=model.status,
                rows_written=model.rows_written,
                created_at=model.created_at,
            )

    # ------------------------------------------------------------------
    # Lineage operations
    # ------------------------------------------------------------------

    def record_lineage(self, feature_view: str, source_info: dict) -> None:
        """Record a lineage entry for a feature view.

        Args:
            feature_view: The name of the feature view.
            source_info: Arbitrary JSON-serializable metadata about the data source.

        Raises:
            FeatureStoreError: On any underlying database error.
        """
        with self._session() as session:
            model = FeatureLineageModel(
                feature_view=feature_view,
                source_info=source_info,
            )
            session.add(model)
            logger.info("Recorded lineage for feature view '%s'", feature_view)

    def get_lineage(self, feature_view: str) -> list[dict]:
        """Retrieve all lineage records for a feature view.

        Args:
            feature_view: The name of the feature view.

        Returns:
            A list of dicts, each containing ``source_info`` and ``recorded_at``.

        Raises:
            FeatureStoreError: On any underlying database error.
        """
        with self._session() as session:
            models = (
                session.execute(
                    select(FeatureLineageModel)
                    .where(FeatureLineageModel.feature_view == feature_view)
                    .order_by(FeatureLineageModel.recorded_at.desc())
                )
                .scalars()
                .all()
            )
            return [
                {
                    "source_info": m.source_info,
                    "recorded_at": m.recorded_at.isoformat() if m.recorded_at else None,
                }
                for m in models
            ]
