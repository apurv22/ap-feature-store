"""Click CLI for the ap-feature-store feature store.

Provides commands to apply feature definitions, materialize features from
the offline store to the online store, serve features via a REST API,
inspect registry status, and diff local definitions against the registry.
"""

import importlib.util
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.table import Table

from featurestore.config import get_settings
from featurestore.exceptions import FeatureStoreError
from featurestore.types import Entity, FeatureView

logger = logging.getLogger(__name__)
console = Console()


def _get_components() -> tuple[Any, Any, Any, Any]:
    """Create registry, offline store, and online store from application settings.

    Returns:
        A tuple of (settings, registry, offline_store, online_store) ready
        for use by CLI commands.

    Raises:
        FeatureStoreError: If components cannot be initialized.
    """
    from featurestore.registry.registry import FeatureRegistry
    from featurestore.store.offline.postgres import PostgresOfflineStore
    from featurestore.store.online.redis_store import RedisOnlineStore

    settings = get_settings()
    registry = FeatureRegistry(postgres_url=settings.postgres_url)
    offline_store = PostgresOfflineStore(settings.postgres_url)
    online_store = RedisOnlineStore(settings.redis_url)
    return settings, registry, offline_store, online_store


def _discover_definitions(repo_path: str) -> tuple[list[FeatureView], list[Entity]]:
    """Discover FeatureView and Entity instances from Python files in a directory.

    Walks the directory tree rooted at ``repo_path``, executing each ``.py`` file
    in an isolated namespace and collecting any module-level ``FeatureView`` or
    ``Entity`` instances.

    Args:
        repo_path: Root directory to scan for Python files containing feature
            definitions.

    Returns:
        A tuple of (feature_views, entities) found across all scanned files.
    """
    feature_views: list[FeatureView] = []
    entities: list[Entity] = []
    repo = Path(repo_path).resolve()

    if not repo.is_dir():
        console.print(f"[red]Error:[/red] Path '{repo_path}' is not a directory")
        return feature_views, entities

    for root, _dirs, files in os.walk(repo):
        for filename in sorted(files):
            if not filename.endswith(".py"):
                continue

            filepath = Path(root) / filename

            # Skip hidden directories and common non-definition locations
            parts = filepath.relative_to(repo).parts
            if any(part.startswith(".") or part == "__pycache__" for part in parts):
                continue

            try:
                spec = importlib.util.spec_from_file_location(
                    f"_feature_def_{filepath.stem}", str(filepath)
                )
                if spec is None or spec.loader is None:
                    continue

                module = importlib.util.module_from_spec(spec)

                # Make featurestore types available in the module's namespace
                # so that definition files don't need to worry about import
                # path resolution.
                sys.modules[spec.name] = module
                try:
                    spec.loader.exec_module(module)  # type: ignore[union-attr]
                finally:
                    sys.modules.pop(spec.name, None)

                # Collect all FeatureView and Entity instances at module level
                for attr_name in dir(module):
                    obj = getattr(module, attr_name)
                    if isinstance(obj, FeatureView):
                        feature_views.append(obj)
                    elif isinstance(obj, Entity):
                        entities.append(obj)

            except Exception as exc:
                logger.debug("Failed to load '%s': %s", filepath, exc)
                console.print(
                    f"[yellow]Warning:[/yellow] Skipped '{filepath}': {exc}"
                )

    return feature_views, entities


@click.group()
@click.option(
    "--log-level",
    type=click.Choice(
        ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        case_sensitive=False,
    ),
    default=None,
    help="Override the log level from settings.",
)
def cli(log_level: str | None) -> None:
    """ap-feature-store: A lightweight self-hosted ML feature store CLI."""
    settings = get_settings()
    effective_level = log_level or settings.log_level
    logging.basicConfig(
        level=getattr(logging, effective_level.upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


@cli.command()
@click.argument("repo_path", default=".")
def apply(repo_path: str) -> None:
    """Apply feature definitions from Python files to the registry.

    Walks REPO_PATH for .py files, discovers FeatureView and Entity instances,
    and upserts each one into the registry.
    """
    console.print(f"[bold]Discovering definitions in:[/bold] {repo_path}")

    feature_views, entities = _discover_definitions(repo_path)

    if not feature_views and not entities:
        console.print("[yellow]No FeatureView or Entity definitions found.[/yellow]")
        return

    console.print(
        f"Found [cyan]{len(feature_views)}[/cyan] feature view(s) and "
        f"[cyan]{len(entities)}[/cyan] entity/entities."
    )

    try:
        _, registry, _, _ = _get_components()
    except FeatureStoreError as exc:
        console.print(f"[red]Error connecting to registry:[/red] {exc}")
        raise SystemExit(1) from exc

    # Apply entities first since feature views may reference them.
    applied_entities = 0
    for entity in entities:
        try:
            registry.apply_entity(entity)
            console.print(f"  [green]Applied entity:[/green] {entity.name}")
            applied_entities += 1
        except FeatureStoreError as exc:
            console.print(
                f"  [red]Failed to apply entity '{entity.name}':[/red] {exc}"
            )

    applied_views = 0
    for fv in feature_views:
        try:
            registry.apply_feature_view(fv)
            console.print(f"  [green]Applied feature view:[/green] {fv.name}")
            applied_views += 1
        except FeatureStoreError as exc:
            console.print(
                f"  [red]Failed to apply feature view '{fv.name}':[/red] {exc}"
            )

    console.print(
        f"\n[bold green]Done.[/bold green] Applied {applied_entities} entity/entities "
        f"and {applied_views} feature view(s)."
    )


@cli.command()
@click.argument("feature_view")
@click.argument("start")
@click.argument("end")
@click.option(
    "--batch-size",
    type=int,
    default=10_000,
    help="Number of rows per batch.",
)
def materialize(
    feature_view: str, start: str, end: str, batch_size: int
) -> None:
    """Materialize features from the offline store to the online store.

    FEATURE_VIEW is the name of the feature view to materialize.
    START and END are ISO-format datetime strings defining the time range.
    """
    from featurestore.materialization.materializer import BatchMaterializer

    try:
        start_time = datetime.fromisoformat(start)
        end_time = datetime.fromisoformat(end)
    except ValueError as exc:
        console.print(
            f"[red]Error parsing datetime:[/red] {exc}\n"
            "Use ISO format, e.g. 2024-01-01T00:00:00"
        )
        raise SystemExit(1) from exc

    console.print(
        f"[bold]Materializing[/bold] [cyan]{feature_view}[/cyan] "
        f"from {start_time.isoformat()} to {end_time.isoformat()}"
    )

    try:
        _, registry, offline_store, online_store = _get_components()
        materializer = BatchMaterializer(
            registry=registry,
            offline_store=offline_store,
            online_store=online_store,
        )
        result = materializer.materialize(
            feature_view_name=feature_view,
            start_time=start_time,
            end_time=end_time,
            batch_size=batch_size,
        )
    except FeatureStoreError as exc:
        console.print(f"[red]Materialization failed:[/red] {exc}")
        raise SystemExit(1) from exc

    console.print(f"[bold green]Materialization complete.[/bold green] Result: {result}")


@cli.command(name="materialize-incremental")
@click.argument("feature_view")
def materialize_incremental(feature_view: str) -> None:
    """Run incremental materialization for a feature view.

    FEATURE_VIEW is the name of the feature view to materialize incrementally.
    Picks up from where the last materialization left off.
    """
    from featurestore.materialization.incremental import IncrementalMaterializer

    console.print(
        f"[bold]Running incremental materialization for[/bold] "
        f"[cyan]{feature_view}[/cyan]"
    )

    try:
        _, registry, offline_store, online_store = _get_components()
        materializer = IncrementalMaterializer(
            registry=registry,
            offline_store=offline_store,
            online_store=online_store,
        )
        result = materializer.materialize_incremental(
            feature_view_name=feature_view,
        )
    except FeatureStoreError as exc:
        console.print(f"[red]Incremental materialization failed:[/red] {exc}")
        raise SystemExit(1) from exc

    console.print(
        f"[bold green]Incremental materialization complete.[/bold green] "
        f"Result: {result}"
    )


@cli.command()
@click.option("--host", default="0.0.0.0", help="Host to bind the server to.")
@click.option("--port", default=8000, type=int, help="Port to bind the server to.")
def serve(host: str, port: int) -> None:
    """Start the feature store REST API server.

    Launches a uvicorn server hosting the FastAPI application for online
    and historical feature serving.
    """
    import uvicorn

    from featurestore.serving.api import app

    console.print(
        f"[bold]Starting feature store server[/bold] on "
        f"[cyan]{host}:{port}[/cyan]"
    )
    uvicorn.run(app, host=host, port=port)


@cli.command()
def status() -> None:
    """Show the current state of the feature store registry.

    Displays registered feature views, entities, and the last materialization
    job for each feature view in Rich tables.
    """
    from sqlalchemy import select

    from featurestore.registry.models import (
        EntityModel,
        MaterializationJobModel,
    )

    try:
        _, registry, _, _ = _get_components()
    except FeatureStoreError as exc:
        console.print(f"[red]Error connecting to registry:[/red] {exc}")
        raise SystemExit(1) from exc

    # --- Feature Views ---
    try:
        feature_views = registry.list_feature_views()
    except FeatureStoreError as exc:
        console.print(f"[red]Error listing feature views:[/red] {exc}")
        raise SystemExit(1) from exc

    fv_table = Table(title="Feature Views")
    fv_table.add_column("Name", style="cyan")
    fv_table.add_column("Entities")
    fv_table.add_column("Features", justify="right")
    fv_table.add_column("TTL (s)", justify="right")
    fv_table.add_column("Owner")
    fv_table.add_column("Description")

    for fv in feature_views:
        fv_table.add_row(
            fv.name,
            ", ".join(fv.entities),
            str(len(fv.features)),
            str(fv.ttl_seconds),
            fv.owner or "-",
            fv.description or "-",
        )

    console.print(fv_table)

    if not feature_views:
        console.print("[yellow]No feature views registered.[/yellow]")

    # --- Entities ---
    try:
        with registry._session() as session:
            entity_models = (
                session.execute(
                    select(EntityModel).order_by(EntityModel.name)
                )
                .scalars()
                .all()
            )
    except FeatureStoreError as exc:
        console.print(f"[red]Error listing entities:[/red] {exc}")
        raise SystemExit(1) from exc

    entity_table = Table(title="Entities")
    entity_table.add_column("Name", style="cyan")
    entity_table.add_column("Join Key")
    entity_table.add_column("Value Type")
    entity_table.add_column("Description")

    for ent in entity_models:
        entity_table.add_row(
            ent.name,
            ent.join_key,
            ent.value_type,
            ent.description or "-",
        )

    console.print(entity_table)

    if not entity_models:
        console.print("[yellow]No entities registered.[/yellow]")

    # --- Last Materialization Job per Feature View ---
    try:
        with registry._session() as session:
            jobs: list[MaterializationJobModel] = []
            for fv in feature_views:
                last_job = (
                    session.execute(
                        select(MaterializationJobModel)
                        .where(MaterializationJobModel.feature_view == fv.name)
                        .order_by(MaterializationJobModel.created_at.desc())
                        .limit(1)
                    )
                    .scalar_one_or_none()
                )
                if last_job is not None:
                    jobs.append(last_job)
    except FeatureStoreError as exc:
        console.print(f"[red]Error listing materialization jobs:[/red] {exc}")
        raise SystemExit(1) from exc

    job_table = Table(title="Last Materialization Jobs")
    job_table.add_column("Feature View", style="cyan")
    job_table.add_column("Status")
    job_table.add_column("Rows Written", justify="right")
    job_table.add_column("Start Time")
    job_table.add_column("End Time")
    job_table.add_column("Created At")

    for job in jobs:
        status_style = {
            "complete": "green",
            "running": "yellow",
            "failed": "red",
            "pending": "dim",
        }.get(job.status, "")
        job_table.add_row(
            job.feature_view,
            f"[{status_style}]{job.status}[/{status_style}]" if status_style else job.status,
            str(job.rows_written),
            job.start_time.isoformat() if job.start_time else "-",
            job.end_time.isoformat() if job.end_time else "-",
            job.created_at.isoformat() if job.created_at else "-",
        )

    console.print(job_table)

    if not jobs:
        console.print("[yellow]No materialization jobs found.[/yellow]")


@cli.command()
@click.argument("repo_path", default=".")
def diff(repo_path: str) -> None:
    """Show differences between local definitions and the registry.

    Discovers FeatureView definitions in REPO_PATH and compares them against
    the current registry state, highlighting added, removed, and changed
    feature views.
    """
    console.print(
        f"[bold]Comparing local definitions in[/bold] '{repo_path}' "
        f"[bold]with registry...[/bold]"
    )

    local_views, local_entities = _discover_definitions(repo_path)

    try:
        _, registry, _, _ = _get_components()
        registry_views = registry.list_feature_views()
    except FeatureStoreError as exc:
        console.print(f"[red]Error connecting to registry:[/red] {exc}")
        raise SystemExit(1) from exc

    local_view_map: dict[str, FeatureView] = {fv.name: fv for fv in local_views}
    registry_view_map: dict[str, FeatureView] = {fv.name: fv for fv in registry_views}

    local_names = set(local_view_map.keys())
    registry_names = set(registry_view_map.keys())

    added = local_names - registry_names
    removed = registry_names - local_names
    common = local_names & registry_names

    has_changes = False

    # --- Added feature views ---
    if added:
        has_changes = True
        added_table = Table(title="New Feature Views (to be added)")
        added_table.add_column("Name", style="green")
        added_table.add_column("Entities")
        added_table.add_column("Features", justify="right")
        for name in sorted(added):
            fv = local_view_map[name]
            added_table.add_row(
                name,
                ", ".join(fv.entities),
                str(len(fv.features)),
            )
        console.print(added_table)

    # --- Removed feature views ---
    if removed:
        has_changes = True
        removed_table = Table(title="Removed Feature Views (in registry, not local)")
        removed_table.add_column("Name", style="red")
        removed_table.add_column("Entities")
        removed_table.add_column("Features", justify="right")
        for name in sorted(removed):
            fv = registry_view_map[name]
            removed_table.add_row(
                name,
                ", ".join(fv.entities),
                str(len(fv.features)),
            )
        console.print(removed_table)

    # --- Changed feature views ---
    changed: list[tuple[str, list[str]]] = []
    for name in sorted(common):
        local_fv = local_view_map[name]
        registry_fv = registry_view_map[name]
        diffs = _diff_feature_views(local_fv, registry_fv)
        if diffs:
            changed.append((name, diffs))

    if changed:
        has_changes = True
        changed_table = Table(title="Changed Feature Views")
        changed_table.add_column("Name", style="yellow")
        changed_table.add_column("Changes")
        for name, diffs in changed:
            changed_table.add_row(name, "\n".join(diffs))
        console.print(changed_table)

    # --- Entity diff summary ---
    local_entity_map: dict[str, Entity] = {e.name: e for e in local_entities}
    try:
        from sqlalchemy import select

        from featurestore.registry.models import EntityModel

        with registry._session() as session:
            reg_entity_models = (
                session.execute(
                    select(EntityModel).order_by(EntityModel.name)
                )
                .scalars()
                .all()
            )
            registry_entity_names = {m.name for m in reg_entity_models}
    except FeatureStoreError:
        registry_entity_names = set()

    local_entity_names = set(local_entity_map.keys())
    added_entities = local_entity_names - registry_entity_names
    removed_entities = registry_entity_names - local_entity_names

    if added_entities:
        has_changes = True
        console.print(
            f"[green]New entities:[/green] {', '.join(sorted(added_entities))}"
        )
    if removed_entities:
        has_changes = True
        console.print(
            f"[red]Removed entities:[/red] {', '.join(sorted(removed_entities))}"
        )

    if not has_changes:
        console.print("[bold green]No differences found.[/bold green]")
    else:
        console.print(
            "\n[dim]Run 'feature-store apply' to apply these changes.[/dim]"
        )


def _diff_feature_views(
    local: FeatureView, registry: FeatureView
) -> list[str]:
    """Compare two FeatureView instances and return a list of human-readable differences.

    Args:
        local: The locally defined feature view.
        registry: The feature view currently stored in the registry.

    Returns:
        A list of strings describing each difference. Empty if they are
        equivalent.
    """
    diffs: list[str] = []

    if local.description != registry.description:
        diffs.append(f"description: '{registry.description}' -> '{local.description}'")

    if local.owner != registry.owner:
        diffs.append(f"owner: '{registry.owner}' -> '{local.owner}'")

    if local.ttl_seconds != registry.ttl_seconds:
        diffs.append(f"ttl_seconds: {registry.ttl_seconds} -> {local.ttl_seconds}")

    if sorted(local.entities) != sorted(registry.entities):
        diffs.append(
            f"entities: {registry.entities} -> {local.entities}"
        )

    if local.tags != registry.tags:
        diffs.append(f"tags: {registry.tags} -> {local.tags}")

    # Compare features
    local_feats = {f.name: f for f in local.features}
    reg_feats = {f.name: f for f in registry.features}

    added_feats = set(local_feats.keys()) - set(reg_feats.keys())
    removed_feats = set(reg_feats.keys()) - set(local_feats.keys())

    for feat_name in sorted(added_feats):
        diffs.append(f"+ feature '{feat_name}' ({local_feats[feat_name].dtype.value})")

    for feat_name in sorted(removed_feats):
        diffs.append(
            f"- feature '{feat_name}' ({reg_feats[feat_name].dtype.value}) [BREAKING]"
        )

    for feat_name in sorted(set(local_feats.keys()) & set(reg_feats.keys())):
        if local_feats[feat_name].dtype != reg_feats[feat_name].dtype:
            diffs.append(
                f"~ feature '{feat_name}' dtype: "
                f"{reg_feats[feat_name].dtype.value} -> "
                f"{local_feats[feat_name].dtype.value} [BREAKING]"
            )

    # Compare data source
    if local.source != registry.source:
        if local.source.query != registry.source.query:
            diffs.append("source query changed")
        if local.source.timestamp_field != registry.source.timestamp_field:
            diffs.append(
                f"source timestamp_field: '{registry.source.timestamp_field}' -> "
                f"'{local.source.timestamp_field}'"
            )
        if local.source.name != registry.source.name:
            diffs.append(
                f"source name: '{registry.source.name}' -> '{local.source.name}'"
            )

    return diffs
