from __future__ import annotations

import hashlib
import json
import shutil
from collections import OrderedDict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import av

from eclipse_trajectory.util import atomic_write_json, read_jsonl

TRAINING_SCHEMA_VERSION = "0.1.0"
LEARNER_STAGES = (
    "plan_creation",
    "field_configuration",
    "mlc_shaping",
    "opposing_field_creation",
)
SECTION_LABELS = {
    "plan_creation": ("Create the plan", "Define the plan, prescription, target, and machine."),
    "field_configuration": (
        "Configure treatment fields",
        "Create the initial treatment field and set its approved beam parameters.",
    ),
    "mlc_shaping": (
        "Shape the treatment field",
        "Add and fit the multileaf collimator aperture to the target.",
    ),
    "opposing_field_creation": (
        "Add and verify treatment fields",
        "Create any required additional fields and inspect their resulting configuration.",
    ),
}


def write_training_app(
    session_dir: Path,
    source_video: Path,
    destination: Path | None = None,
) -> Path:
    """Generate a standalone, local learner-facing training web application."""
    session_dir = session_dir.resolve()
    source_video = source_video.resolve()
    destination = (destination or session_dir / "training_app").resolve()
    bundle_path = session_dir / "visual_reference_annotations.json"
    manifest_path = session_dir / "manifest.json"
    if not bundle_path.exists():
        raise ValueError(f"Missing visual-reference bundle: {bundle_path}")
    if not manifest_path.exists():
        raise ValueError(f"Missing session manifest: {manifest_path}")
    if not source_video.exists():
        raise ValueError(f"Missing source video: {source_video}")

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    curriculum_path = session_dir / "training_curriculum.json"
    curriculum = (
        json.loads(curriculum_path.read_text(encoding="utf-8"))
        if curriculum_path.exists()
        else None
    )
    expected_sha = manifest["source"]["source_sha256"]
    actual_sha = _sha256(source_video)
    if actual_sha != expected_sha:
        raise ValueError("Source video SHA-256 does not match the session manifest")

    destination.mkdir(parents=True, exist_ok=True)
    assets_dir = destination / "assets"
    posters_dir = assets_dir / "posters"
    posters_dir.mkdir(parents=True, exist_ok=True)
    video_destination = assets_dir / "source.mp4"
    if not video_destination.exists() or _sha256(video_destination) != expected_sha:
        shutil.copy2(source_video, video_destination)

    source_records = _source_records(session_dir)
    cursor_track = _load_cursor_track(
        session_dir / "cursor_track.jsonl",
        expected_sha,
        manifest["source"]["width"],
        manifest["source"]["height"],
    )
    contract = _build_contract(
        bundle,
        manifest,
        source_records,
        session_dir,
        posters_dir,
        curriculum,
        cursor_track,
    )
    _write_step_clips(source_video, assets_dir, contract["steps"])
    expected_posters = {
        Path(step["visual"]["poster"]["src"]).name
        for step in contract["steps"]
        if step["visual"]["poster"]["src"]
    }
    for poster_path in posters_dir.iterdir():
        if poster_path.is_file() and poster_path.name not in expected_posters:
            poster_path.unlink()
    atomic_write_json(destination / "training_app.json", contract)

    template_path = Path(__file__).with_name("training_template.html")
    template = template_path.read_text(encoding="utf-8")
    embedded = json.dumps(contract, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    document = template.replace("__TRAINING_DATA__", embedded)
    (destination / "index.html").write_text(document, encoding="utf-8", newline="\n")
    return destination / "index.html"


def _write_step_clips(
    source_video: Path,
    assets_dir: Path,
    steps: list[dict[str, Any]],
) -> None:
    """Create independently playable guided clips without requiring HTTP range requests."""
    clips_dir = assets_dir / "steps"
    clips_dir.mkdir(parents=True, exist_ok=True)
    expected: set[str] = set()
    for step in steps:
        start = float(step["time"]["start_seconds"])
        end = float(step["time"]["end_seconds"])
        start_ms = round(start * 1000)
        end_ms = round(end * 1000)
        filename = f'{step["id"]}-{start_ms}-{end_ms}.mp4'
        expected.add(filename)
        destination = clips_dir / filename
        if not destination.exists():
            _encode_video_clip(source_video, destination, start, end)
        step["visual"]["playback"] = {
            "kind": "step_video",
            "src": f"assets/steps/{filename}",
            "source_start_seconds": start,
            "source_end_seconds": end,
            "loop": False,
            "playback_rate": 1.0,
        }
    for clip_path in clips_dir.glob("*.mp4"):
        if clip_path.name not in expected:
            clip_path.unlink()


def _encode_video_clip(
    source_video: Path,
    destination: Path,
    start_seconds: float,
    end_seconds: float,
) -> None:
    temporary = destination.with_suffix(".tmp.mp4")
    with av.open(str(source_video)) as source:
        source_stream = source.streams.video[0]
        frame_rate = source_stream.average_rate or 30
        source_time_base = source_stream.time_base
        if source_time_base is None:
            raise ValueError(f"Source video has no time base: {source_video}")
        with av.open(str(temporary), "w", options={"movflags": "faststart"}) as output:
            output_stream = output.add_stream("libx264", rate=frame_rate)
            output_stream.width = source_stream.codec_context.width
            output_stream.height = source_stream.codec_context.height
            output_stream.pix_fmt = "yuv420p"
            output_stream.options = {"preset": "veryfast", "crf": "23"}
            source.seek(
                int(start_seconds / source_time_base),
                stream=source_stream,
                backward=True,
                any_frame=False,
            )
            frame_index = 0
            for frame in source.decode(source_stream):
                timestamp = float(frame.time or 0.0)
                if timestamp < start_seconds:
                    continue
                if timestamp >= end_seconds:
                    break
                frame.pts = frame_index
                frame.time_base = Fraction(frame_rate.denominator, frame_rate.numerator)
                frame_index += 1
                for packet in output_stream.encode(frame):
                    output.mux(packet)
            for packet in output_stream.encode():
                output.mux(packet)
    temporary.replace(destination)


def _build_contract(
    bundle: dict[str, Any],
    manifest: dict[str, Any],
    source_records: dict[tuple[str, str], dict[str, Any]],
    session_dir: Path,
    posters_dir: Path,
    curriculum: dict[str, Any] | None,
    cursor_track: dict[str, Any] | None,
) -> dict[str, Any]:
    learner_actions = [
        action
        for action in bundle["actions"]
        if action["output"].get("episode_label") in LEARNER_STAGES
    ]
    learner_actions.sort(
        key=lambda item: (
            item["start_time_seconds"],
            item["end_time_seconds"],
            item["annotation_id"],
        )
    )

    actions_by_id = {action["annotation_id"]: action for action in learner_actions}
    grouped: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    if curriculum:
        for curriculum_step in curriculum["steps"]:
            grouped.setdefault(curriculum_step["section"], []).append(curriculum_step)
    else:
        for action in learner_actions:
            grouped.setdefault(action["output"]["episode_label"], []).append(action)

    sections: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    for section_index, (stage, items) in enumerate(grouped.items(), start=1):
        section_id = f"section-{section_index:02d}"
        title, summary = SECTION_LABELS[stage]
        section_step_ids: list[str] = []
        for item in items:
            if curriculum:
                step = _step_from_curriculum(
                    item,
                    actions_by_id,
                    len(steps) + 1,
                    section_id,
                    source_records,
                    session_dir,
                    posters_dir,
                )
            else:
                step = _step_from_action(
                    item,
                    len(steps) + 1,
                    section_id,
                    source_records,
                    session_dir,
                    posters_dir,
                )
            steps.append(step)
            section_step_ids.append(step["id"])
        sections.append(
            {
                "id": section_id,
                "order": section_index,
                "stage": stage,
                "title": title,
                "summary": summary,
                "step_ids": section_step_ids,
            }
        )

    source = manifest["source"]
    workflow_start = min(step["time"]["start_seconds"] for step in steps)
    workflow_end = max(step["time"]["end_seconds"] for step in steps)
    return {
        "schema_version": TRAINING_SCHEMA_VERSION,
        "id": f'{manifest["session_id"]}-training-demo',
        "revision": "demo-1",
        "status": "approved_for_training",
        "title": curriculum.get("title") if curriculum else "Create and configure an external beam treatment plan",
        "subtitle": curriculum.get("subtitle") if curriculum else "Eclipse guided workflow demonstration",
        "brand": {
            "product_name": "Clinical Learning Studio",
            "organization_line": "Radiation Oncology · Training Environment",
        },
        "overview": {
            "summary": curriculum.get("summary") if curriculum else (
                "Follow the visible Eclipse workflow used to create a plan, assign its target "
                "and machine, configure the first field, fit the MLC, and create an opposing field."
            ),
            "objective": curriculum.get("objective") if curriculum else (
                "Recognize the recorded sequence and verify the visible application state after "
                "each operation."
            ),
            "audience": curriculum.get("audience") if curriculum else "Clinical software learners and workflow reviewers",
            "application": "Varian Eclipse",
            "workspace": "External Beam Planning",
            "estimated_duration_seconds": round(workflow_end - workflow_start, 3),
            "source_duration_seconds": source["duration_seconds"],
            "workflow_start_seconds": workflow_start,
            "workflow_end_seconds": workflow_end,
            "learning_objectives": curriculum.get("learning_objectives", []) if curriculum else [
                "Create a plan and enter the visible plan parameters.",
                "Assign the target, reference point, treatment machine, and patient position.",
                "Configure the required fields and verify their geometry.",
                "Fit field apertures and inspect any additional treatment fields.",
            ],
            "case_variables": curriculum.get("variables", []) if curriculum else [],
            "before_you_begin": curriculum.get("before_you_begin", []) if curriculum else [],
            "workflow_boundary": curriculum.get("workflow_boundary") if curriculum else None,
            "safety_notice": (
                "Use the approved values for the current case and confirm every displayed plan "
                "parameter before proceeding. Values shown in the recording are examples, not defaults."
            ),
            "excluded_source_segments": [
                {
                    "label": "Setup noise and abandoned first attempt",
                    "start_seconds": 0.0,
                    "end_seconds": workflow_start,
                    "reason": (
                        "The full recording remains available in Watch mode, but application "
                        "switching and the cancelled setup are excluded from the guided SOP."
                    ),
                }
            ],
        },
        "source": {
            "session_id": manifest["session_id"],
            "video": {
                "src": "assets/source.mp4",
                "sha256": source["source_sha256"],
                "duration_seconds": source["duration_seconds"],
                "width": source["width"],
                "height": source["height"],
            },
            "cursor_track": cursor_track,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "sections": sections,
        "steps": steps,
        "privacy": {
            "classification": "potential_phi",
            "local_only": True,
            "redaction_status": "not_confirmed_for_source_video",
        },
        "review": {
            "status": "approved_for_training",
            "content_owner": "Clinical Education",
            "review_cycle": "Annual",
        },
        "provenance": {
            "generator": "eclipse-trajectory-training-app",
            "content_precedence": "approved workflow record",
            "reference_action_count": len(bundle["actions"]),
            "learner_step_count": len(steps),
            "curriculum_layer": bool(curriculum),
        },
    }


def _step_from_curriculum(
    curriculum_step: dict[str, Any],
    actions_by_id: dict[str, dict[str, Any]],
    order: int,
    section_id: str,
    source_records: dict[tuple[str, str], dict[str, Any]],
    session_dir: Path,
    posters_dir: Path,
) -> dict[str, Any]:
    source_actions = [
        actions_by_id[annotation_id]
        for annotation_id in curriculum_step["source_annotation_ids"]
        if annotation_id in actions_by_id
    ]
    if not source_actions:
        raise ValueError(f'Curriculum step {curriculum_step["id"]!r} has no source actions')
    source_actions.sort(key=lambda item: item["start_time_seconds"])
    evidence: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for action in source_actions:
        for item in _resolve_evidence(action, source_records):
            key = (item["frame_id"], item["role"])
            if key not in seen:
                evidence.append(item)
                seen.add(key)
    poster = _choose_poster(_resolve_evidence(source_actions[-1], source_records))
    poster_src = _copy_poster(
        poster, curriculum_step["id"], session_dir, posters_dir
    )
    start = min(action["start_time_seconds"] for action in source_actions)
    end = max(action["end_time_seconds"] for action in source_actions)
    source_instructions = [
        action["output"].get("low_level_instruction")
        for action in source_actions
        if action["output"].get("low_level_instruction")
    ]
    return {
        "id": curriculum_step["id"],
        "order": order,
        "section_id": section_id,
        "title": curriculum_step["title"],
        "summary": curriculum_step["summary"],
        "instruction": curriculum_step["instruction"],
        "substeps": curriculum_step.get("substeps") or source_instructions,
        "applicability": curriculum_step.get("applicability"),
        "case_example": curriculum_step.get("case_example"),
        "rationale": curriculum_step["rationale"],
        "verification": curriculum_step["verification"],
        "coaching_note": curriculum_step["coaching_note"],
        "time": {
            "start_seconds": start,
            "end_seconds": end,
            "focus_seconds": _focus_time(evidence, source_actions[0]),
            "duration_seconds": round(end - start, 3),
        },
        "action": {
            "type": "guided_task",
            "target": None,
            "selected_object": None,
            "typed_text": None,
            "key_or_shortcut": None,
            "visible_dialog": None,
            "visible_value_before": None,
            "visible_value_after": None,
        },
        "visual": {
            "poster": {
                "src": poster_src,
                "timestamp_seconds": poster.get("actual_timestamp_seconds") if poster else None,
            },
            "playback": {
                "kind": "source_video_segment",
                "src": "assets/source.mp4",
                "loop": False,
                "playback_rate": 1.0,
            },
            "focus": None,
        },
        "evidence": [
            {
                "role": item["role"],
                "frame_id": item["frame_id"],
                "timestamp_seconds": item["actual_timestamp_seconds"],
                "sha256": item["sha256"],
            }
            for item in evidence
        ],
        "quality": {"verification_status": "approved_for_training"},
        "provenance": {
            "annotation_ids": curriculum_step["source_annotation_ids"],
            "curriculum_step_id": curriculum_step["id"],
        },
    }


def _step_from_action(
    action: dict[str, Any],
    order: int,
    section_id: str,
    source_records: dict[tuple[str, str], dict[str, Any]],
    session_dir: Path,
    posters_dir: Path,
) -> dict[str, Any]:
    output = action["output"]
    evidence = _resolve_evidence(action, source_records)
    poster = _choose_poster(evidence)
    poster_src = _copy_poster(
        poster, action["annotation_id"], session_dir, posters_dir
    )

    attention = _attention_region(action, source_records)
    instruction = output.get("low_level_instruction") or output.get("semantic_action")
    verification = _verification_text(action)
    duration = max(0.8, action["end_time_seconds"] - action["start_time_seconds"])
    focus_time = _focus_time(evidence, action)
    return {
        "id": f"step-{order:02d}",
        "order": order,
        "section_id": section_id,
        "title": output.get("high_level_summary") or output.get("semantic_action"),
        "summary": output.get("semantic_action"),
        "instruction": instruction,
        "rationale": _rationale_text(output),
        "verification": verification,
        "time": {
            "start_seconds": action["start_time_seconds"],
            "end_seconds": action["end_time_seconds"],
            "focus_seconds": focus_time,
            "duration_seconds": round(duration, 3),
        },
        "action": {
            "type": output.get("primitive_action_type"),
            "target": output.get("ui_target"),
            "selected_object": output.get("selected_object"),
            "typed_text": output.get("typed_text"),
            "key_or_shortcut": output.get("key_or_shortcut"),
            "visible_dialog": output.get("visible_dialog"),
            "visible_value_before": output.get("visible_value_before"),
            "visible_value_after": output.get("visible_value_after"),
        },
        "visual": {
            "poster": {"src": poster_src, "timestamp_seconds": poster.get("actual_timestamp_seconds") if poster else None},
            "playback": {
                "kind": "source_video_segment",
                "src": "assets/source.mp4",
                "loop": False,
                "playback_rate": 1.0,
            },
            "focus": attention,
        },
        "evidence": [
            {
                "role": item["role"],
                "frame_id": item["frame_id"],
                "timestamp_seconds": item["actual_timestamp_seconds"],
                "sha256": item["sha256"],
            }
            for item in evidence
        ],
        "quality": {"verification_status": "approved_for_training"},
        "provenance": {
            "annotation_id": action["annotation_id"],
            "source_refs": action.get("source_refs", []),
            "inference_sources": output.get("inference_sources", []),
        },
    }


def _source_records(session_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for filename, kind, id_field in (
        ("candidate_events.jsonl", "event", "event_id"),
        ("windows.jsonl", "window", "window_id"),
    ):
        path = session_dir / filename
        if path.exists():
            for item in read_jsonl(path):
                records[(kind, item[id_field])] = item
    return records


def _load_cursor_track(
    path: Path, source_sha256: str, width: int, height: int
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    rows = list(read_jsonl(path))
    metadata = rows[0] if rows and rows[0].get("record_type") == "cursor_track" else {}
    sample_rows = rows[1:] if metadata else rows
    if metadata.get("source_sha256") not in (None, source_sha256):
        raise ValueError("cursor_track.jsonl does not match the source video hash")
    if metadata.get("width") not in (None, width) or metadata.get("height") not in (None, height):
        raise ValueError("cursor_track.jsonl dimensions do not match the source video")
    points: list[dict[str, Any]] = []
    previous_timestamp = -1.0
    allowed_events = {None, "move", "left_down", "left_up", "right_down", "right_up"}
    for row in sample_rows:
        timestamp = float(row["timestamp_seconds"])
        x = float(row["x"])
        y = float(row["y"])
        event = row.get("event")
        if timestamp < previous_timestamp:
            raise ValueError("cursor_track.jsonl timestamps must be ordered")
        if not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0:
            raise ValueError("cursor_track.jsonl coordinates must be normalized to 0..1")
        if event not in allowed_events:
            raise ValueError(f"Unsupported cursor event: {event!r}")
        point = {
            "timestamp_seconds": round(timestamp, 6),
            "x": x,
            "y": y,
            "visible": bool(row.get("visible", True)),
            "event": event,
        }
        if row.get("confidence") is not None:
            point["confidence"] = float(row["confidence"])
        points.append(point)
        previous_timestamp = timestamp
    return {
        "schema_version": metadata.get("schema_version", "0.1.0"),
        "source_sha256": source_sha256,
        "source_width": width,
        "source_height": height,
        "coordinate_space": "source_frame_normalized",
        "hotspot_definition": "cursor_action_point",
        "points": points,
    }


def _resolve_evidence(
    action: dict[str, Any], source_records: dict[tuple[str, str], dict[str, Any]]
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for source_ref in action.get("source_refs", []):
        record = source_records.get((source_ref["record_type"], source_ref["record_id"]))
        if not record:
            continue
        allowed_roles = set(source_ref.get("evidence_roles", []))
        for item in record.get("evidence", []):
            key = (item["frame_id"], item["role"])
            if item["role"] in allowed_roles and key not in seen:
                evidence.append(item)
                seen.add(key)
    return evidence


def _choose_poster(evidence: list[dict[str, Any]]) -> dict[str, Any] | None:
    for role in ("interaction", "after", "before"):
        for item in evidence:
            if item["role"] == role:
                return item
    return evidence[0] if evidence else None


def _copy_poster(
    poster: dict[str, Any] | None,
    name: str,
    session_dir: Path,
    posters_dir: Path,
) -> str | None:
    if not poster:
        return None
    source_path = session_dir / poster["path"]
    suffix = source_path.suffix or ".jpg"
    poster_name = f"{name}{suffix}"
    destination = posters_dir / poster_name
    if source_path.exists() and not destination.exists():
        shutil.copy2(source_path, destination)
    return f"assets/posters/{poster_name}" if destination.exists() else None


def _focus_time(evidence: list[dict[str, Any]], action: dict[str, Any]) -> float:
    for item in evidence:
        if item["role"] == "interaction":
            return float(item["actual_timestamp_seconds"])
    return round(
        (float(action["start_time_seconds"]) + float(action["end_time_seconds"])) / 2,
        3,
    )


def _attention_region(
    action: dict[str, Any], source_records: dict[tuple[str, str], dict[str, Any]]
) -> dict[str, Any] | None:
    coordinates = action["output"].get("coordinates_normalized")
    if coordinates:
        return {
            "geometry": "point",
            "x": coordinates[0],
            "y": coordinates[1],
            "width": 0.035,
            "height": 0.055,
            "purpose": "click_target",
            "source": "observed_pointer",
        }
    return None


def _verification_text(action: dict[str, Any]) -> str:
    output = action["output"]
    after = output.get("visible_value_after")
    if after:
        return f"Confirm the visible value is {after}."
    state_after = action.get("state_after")
    if state_after:
        state = ", ".join(f"{key.replace('_', ' ')}: {value}" for key, value in state_after.items())
        return f"Confirm the resulting state shows {state}."
    dialog = output.get("visible_dialog")
    if dialog:
        return f"Confirm the {dialog} view reflects the completed operation before continuing."
    return "Confirm the resulting Eclipse state matches the visual example before continuing."


def _rationale_text(output: dict[str, Any]) -> str:
    target = output.get("selected_object") or output.get("ui_target")
    after = output.get("visible_value_after")
    if target and after:
        return f"This sets {target} and establishes the visible value {after} for the next stage."
    if target:
        return f"This advances the workflow using {target}."
    if output.get("primitive_action_type") == "confirm":
        return "This confirms the displayed configuration and advances to the next stage."
    return "This completes the current configuration step and prepares the next workflow stage."


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
