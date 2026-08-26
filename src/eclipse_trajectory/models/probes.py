from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eclipse_trajectory.models.local_vlm import LocalOpenAICompatibleBackend
from eclipse_trajectory.privacy.redact import suppress_probe_identifiers
from eclipse_trajectory.schemas import EvidenceRef, WindowRecord
from eclipse_trajectory.util import canonical_hash, read_jsonl

PROBE_PROMPT_VERSION = "0.3.0"

PROBE_SYSTEM_PROMPT = """You inspect Varian Eclipse screenshots for retrospective workflow research.
Separate direct visual observation from cautious inference. Never transcribe or repeat patient, plan,
course, field, or medical-record identifiers. Never infer clinical rationale. Do not report numeric
identifiers. Visibly changed configuration values may be reported when they are necessary to describe
the operation. Do not copy document titles, usernames, organization names, or unrelated identifying
text. For a single frame, describe only the current visible screen state; it cannot prove an action or
transition. For a window, compare the labeled frames in temporal order and describe only visible
changes. A five-second window can contain two consecutive operations; report both in order when both
are supported. Prefer literal UI outcomes such as a dialog opening, a selection changing, fields being
populated, or progress completing. Do not invent an intention such as comparing, reviewing, or
preparing when the frames only establish navigation or a state change. Keep each text field to one
concise sentence of at most 45 words and return no more than three uncertainties. Return JSON only.

Stage glossary: workspace_navigation means switching applications, Eclipse workspaces, or visible
screens; context_selection means selecting an anonymous patient/plan context; image_or_structure_review
means viewing images, contours, or structures without visible editing; beam_or_field_setup means a
beam/field planning workspace or visible field configuration; plan_parameter_editing requires a visible
parameter edit; optimization_setup_or_run and dose_calculation_or_review require those visible tools or
progress states; plan_evaluation means visible evaluation views such as dose review; waiting_or_progress
requires a visible wait/progress state. Use unknown_stage when none is supported."""


def run_vlm_probe(
    session_dir: Path,
    endpoint: str,
    model: str,
    scope: str,
    window_index: int,
    frame_role: str = "interaction",
    redact_likely_identifiers: bool = True,
) -> dict[str, Any]:
    if scope not in {"frame", "window"}:
        raise ValueError("--scope must be frame or window")
    if frame_role not in {"before", "interaction", "after"}:
        raise ValueError("--frame-role must be before, interaction, or after")
    session_dir = session_dir.resolve()
    windows = [
        WindowRecord.model_validate(item) for item in read_jsonl(session_dir / "windows.jsonl")
    ]
    if window_index < 0 or window_index >= len(windows):
        raise ValueError(f"--window-index must be between 0 and {len(windows) - 1}")
    window = windows[window_index]
    if scope == "window":
        evidence = window.evidence
    else:
        evidence = [item for item in window.evidence if item.role == frame_role]
    if not evidence:
        raise ValueError("The selected window does not contain the requested evidence")

    backend = LocalOpenAICompatibleBackend(endpoint, model, session_dir)
    backend.require_model()
    prompt = probe_prompt(scope, window, evidence)
    output = backend.infer_probe(scope, PROBE_SYSTEM_PROMPT, prompt, evidence)
    if redact_likely_identifiers:
        output = suppress_probe_identifiers(output)

    completed_at = datetime.now(timezone.utc).isoformat()
    probe_id = (
        "probe_"
        + canonical_hash(
            {
                "completed_at": completed_at,
                "scope": scope,
                "window_id": window.window_id,
                "frame_role": frame_role if scope == "frame" else None,
                "model": model,
            }
        )[:16]
    )
    record: dict[str, Any] = {
        "schema_version": "0.1.0",
        "probe_id": probe_id,
        "scope": scope,
        "source_window_id": window.window_id,
        "window_start_time_seconds": window.start_time_seconds,
        "window_end_time_seconds": window.end_time_seconds,
        "frame_role": frame_role if scope == "frame" else None,
        "evidence": [item.model_dump(mode="json") for item in evidence],
        "raw_response": backend.last_raw_text,
        "normalized_output": output.model_dump(mode="json"),
        "provenance": {
            **backend.provenance,
            "probe_prompt_version": PROBE_PROMPT_VERSION,
        },
        "completed_at_utc": completed_at,
    }
    output_path = session_dir / "vlm_probes.jsonl"
    with output_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
    return record


def probe_prompt(scope: str, window: WindowRecord, evidence: list[EvidenceRef]) -> str:
    source = {
        "scope": scope,
        "window_id": window.window_id,
        "window_start_time_seconds": window.start_time_seconds,
        "window_end_time_seconds": window.end_time_seconds,
        "evidence_roles": [item.role for item in evidence],
    }
    if scope == "frame":
        task = (
            "Describe the visible screen state in this one frame. State what activity might be "
            "consistent with it, but do not claim that an action occurred or a transition happened. "
            "Set visible_transition to null."
        )
    else:
        task = (
            "Compare the ordered frames across this five-second window. Describe the visible state "
            "transition and the user activity it cautiously supports. If two operations are visible, "
            "name both in temporal order. Describe what changed in the interface rather than why the "
            "user might have done it. Do not infer an exact click, keystroke, or value unless directly "
            "visible."
        )
    return f"{task}\nSource metadata: {json.dumps(source, sort_keys=True)}"
