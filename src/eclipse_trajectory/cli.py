from __future__ import annotations

import json
import webbrowser
from pathlib import Path
from typing import Annotated

import typer

from eclipse_trajectory.config import load_config
from eclipse_trajectory.export.timeline import write_timeline
from eclipse_trajectory.export.training import write_training_app
from eclipse_trajectory.ingest.video import inspect_video
from eclipse_trajectory.models.imported_annotations import import_annotation_bundle
from eclipse_trajectory.models.local_vlm import LocalOpenAICompatibleBackend
from eclipse_trajectory.models.probes import run_vlm_probe
from eclipse_trajectory.pipeline import (
    deterministic_actions,
    run_local_inference,
    run_local_window_inference,
    run_pipeline,
)
from eclipse_trajectory.schemas import ActionRecord, CandidateEvent
from eclipse_trajectory.synthesis.hierarchy import synthesize_hierarchy
from eclipse_trajectory.util import atomic_write_jsonl, read_jsonl

app = typer.Typer(
    name="eclipse-trajectory",
    help="Local-first evidence extraction from Eclipse screen recordings.",
    no_args_is_help=True,
)


@app.command("inspect")
def inspect_command(
    input_video: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
) -> None:
    """Inspect technical metadata and calculate the stable source hash."""
    metadata = inspect_video(input_video)
    typer.echo(json.dumps(metadata.model_dump(mode="json"), indent=2, sort_keys=True))


@app.command("run")
def run_command(
    input_video: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    config: Annotated[
        Path,
        typer.Option("--config", exists=True, dir_okay=False, readable=True),
    ] = Path("configs/offline.yaml"),
) -> None:
    """Run inspection, detection, evidence extraction, fallback inference, and export."""
    session_dir = run_pipeline(input_video, load_config(config))
    typer.echo(str(session_dir))


@app.command("preprocess")
def preprocess_command(
    input_video: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    config: Annotated[
        Path,
        typer.Option("--config", exists=True, dir_okay=False, readable=True),
    ] = Path("configs/offline.yaml"),
) -> None:
    """Create the complete deterministic extraction baseline (resumable by stage)."""
    session_dir = run_pipeline(input_video, load_config(config))
    typer.echo(str(session_dir))


@app.command("detect")
def detect_command(
    session_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
) -> None:
    """Validate and report the already extracted window/event records."""
    windows = list(read_jsonl(session_directory / "windows.jsonl"))
    events = list(read_jsonl(session_directory / "candidate_events.jsonl"))
    typer.echo(json.dumps({"windows": len(windows), "candidate_events": len(events)}))


@app.command("infer-actions")
def infer_actions_command(
    session_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    backend: Annotated[str, typer.Option("--backend")] = "deterministic",
    endpoint: Annotated[str, typer.Option("--endpoint")] = "http://127.0.0.1:11434/v1",
    model: Annotated[str | None, typer.Option("--model")] = None,
    max_events: Annotated[
        int | None,
        typer.Option("--max-events", min=1, help="Process only this many pending events."),
    ] = None,
    redact_likely_identifiers: Annotated[
        bool, typer.Option("--redact-likely-identifiers/--retain-identifiers")
    ] = True,
) -> None:
    """Infer actions with the deterministic fallback or a localhost multimodal server."""
    if backend == "deterministic":
        if max_events is not None:
            raise typer.BadParameter("--max-events is only valid for local inference")
        events = [
            CandidateEvent.model_validate(item)
            for item in read_jsonl(session_directory / "candidate_events.jsonl")
        ]
        actions = deterministic_actions(events)
        atomic_write_jsonl(session_directory / "actions.jsonl", actions)
        synthesize_hierarchy(session_directory)
        write_timeline(session_directory, actions)
        result = {"actions": len(actions), "backend": backend, "complete": True}
    elif backend == "local-openai-compatible":
        if not model:
            raise typer.BadParameter("--model is required for local-openai-compatible")
        try:
            progress = run_local_inference(
                session_directory,
                endpoint,
                model,
                redact_likely_identifiers=redact_likely_identifiers,
                max_events=max_events,
            )
        except (RuntimeError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        result = {
            "actions": len(progress.actions),
            "backend": backend,
            "processed_this_run": progress.processed_this_run,
            "completed_events": progress.completed_events,
            "total_events": progress.total_events,
            "complete": progress.complete,
            "active_results_updated": progress.complete,
        }
    else:
        raise typer.BadParameter("--backend must be deterministic or local-openai-compatible")
    typer.echo(json.dumps(result))


@app.command("infer-windows")
def infer_windows_command(
    session_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    endpoint: Annotated[str, typer.Option("--endpoint")] = "http://127.0.0.1:11434/v1",
    model: Annotated[str, typer.Option("--model")] = "qwen3-vl:4b-instruct",
    max_windows: Annotated[
        int | None,
        typer.Option("--max-windows", min=1, help="Process only this many pending windows."),
    ] = None,
    redact_likely_identifiers: Annotated[
        bool, typer.Option("--redact-likely-identifiers/--retain-identifiers")
    ] = True,
) -> None:
    """Infer visible activity from every overlapping five-second window."""
    try:
        progress = run_local_window_inference(
            session_directory,
            endpoint,
            model,
            redact_likely_identifiers=redact_likely_identifiers,
            max_windows=max_windows,
        )
    except (RuntimeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        json.dumps(
            {
                "actions": len(progress.actions),
                "backend": "local-openai-compatible-window-inference",
                "processed_this_run": progress.processed_this_run,
                "completed_windows": progress.completed_windows,
                "total_windows": progress.total_windows,
                "complete": progress.complete,
                "active_results_updated": progress.complete,
            }
        )
    )


@app.command("vlm-status")
def vlm_status_command(
    endpoint: Annotated[str, typer.Option("--endpoint")] = "http://127.0.0.1:11434/v1",
    model: Annotated[str | None, typer.Option("--model")] = None,
) -> None:
    """Check a localhost OpenAI-compatible server and list its available models."""
    try:
        backend = LocalOpenAICompatibleBackend(endpoint, model or "", Path.cwd())
        models = backend.available_models()
    except (RuntimeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        json.dumps(
            {
                "endpoint": endpoint.rstrip("/"),
                "reachable": True,
                "models": models,
                "requested_model": model,
                "requested_model_available": model in models if model else None,
            }
        )
    )


@app.command("probe-vlm")
def probe_vlm_command(
    session_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    scope: Annotated[
        str, typer.Option("--scope", help="Analyze one window or one frame.")
    ] = "window",
    window_index: Annotated[int, typer.Option("--window-index", min=0)] = 0,
    frame_role: Annotated[str, typer.Option("--frame-role")] = "interaction",
    endpoint: Annotated[str, typer.Option("--endpoint")] = "http://127.0.0.1:11434/v1",
    model: Annotated[str, typer.Option("--model")] = "qwen3-vl:4b-instruct",
    redact_likely_identifiers: Annotated[
        bool, typer.Option("--redact-likely-identifiers/--retain-identifiers")
    ] = True,
) -> None:
    """Analyze one extracted five-second window or one of its evidence frames."""
    try:
        record = run_vlm_probe(
            session_directory,
            endpoint,
            model,
            scope,
            window_index,
            frame_role,
            redact_likely_identifiers,
        )
    except (RuntimeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    output = record["normalized_output"]
    typer.echo(
        json.dumps(
            {
                "probe_id": record["probe_id"],
                "scope": record["scope"],
                "source_window_id": record["source_window_id"],
                "frame_role": record["frame_role"],
                "workflow_stage": output["workflow_stage"],
                "confidence": output["confidence"],
                "has_visible_transition": bool(output["visible_transition"]),
                "artifact": str((session_directory / "vlm_probes.jsonl").resolve()),
            }
        )
    )


@app.command("import-annotations")
def import_annotations_command(
    session_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    annotation_bundle: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
) -> None:
    """Import evidence-linked expert or offline-VLM outputs into standard action artifacts."""
    actions = import_annotation_bundle(session_directory, annotation_bundle)
    typer.echo(json.dumps({"actions": len(actions), "backend": "imported_local_vlm"}))


@app.command("synthesize")
def synthesize_command(
    session_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
) -> None:
    """Reconcile ordered action records into episodes and a session summary."""
    episodes, session = synthesize_hierarchy(session_directory)
    typer.echo(
        json.dumps(
            {
                "episodes": len(episodes),
                "executive_summary_available": bool(session["executive_summary"]),
            }
        )
    )


@app.command("review")
def review_command(
    session_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
) -> None:
    """Open the local evidence timeline (correction editing is not yet implemented)."""
    timeline = (session_directory / "timeline.html").resolve()
    actions_path = session_directory / "actions.jsonl"
    if actions_path.exists():
        actions = [ActionRecord.model_validate(item) for item in read_jsonl(actions_path)]
        write_timeline(session_directory, actions)
    elif not timeline.exists():
        raise typer.BadParameter(f"No actions or timeline found in {session_directory}")
    if open_browser:
        webbrowser.open(timeline.as_uri())
    typer.echo(str(timeline))


@app.command("export")
def export_command(
    session_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    output_format: Annotated[str, typer.Option("--format")] = "jsonl",
) -> None:
    """Validate the baseline local export and print its artifact paths."""
    if output_format != "jsonl":
        raise typer.BadParameter("The first release supports only --format jsonl")
    required = ["actions.jsonl", "episodes.jsonl", "session.json", "manifest.json"]
    missing = [name for name in required if not (session_directory / name).exists()]
    if missing:
        raise typer.BadParameter(f"Missing export artifacts: {', '.join(missing)}")
    typer.echo(json.dumps({name: str((session_directory / name).resolve()) for name in required}))


@app.command("build-training-app")
def build_training_app_command(
    session_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    source_video: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    destination: Annotated[Path | None, typer.Option("--destination")] = None,
) -> None:
    """Build a standalone guided training web app from an approved session workflow."""
    try:
        index = write_training_app(session_directory, source_video, destination)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        json.dumps(
            {
                "index": str(index),
                "training_data": str(index.with_name("training_app.json")),
                "open": index.as_uri(),
            }
        )
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
