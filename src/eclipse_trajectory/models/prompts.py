from __future__ import annotations

import json

from eclipse_trajectory.schemas import CandidateEvent

PROMPT_VERSION = "0.3.1"

WORKFLOW_STAGE_LABELS = [
    "context_selection",
    "workspace_navigation",
    "image_or_structure_review",
    "beam_or_field_setup",
    "plan_parameter_editing",
    "optimization_setup_or_run",
    "dose_calculation_or_review",
    "plan_evaluation",
    "documentation_or_export",
    "waiting_or_progress",
    "unknown_stage",
]

SYSTEM_PROMPT = """You analyze silent screen-recording evidence from Varian Eclipse for retrospective
research. Report only operations visibly supported by the ordered frames. Distinguish observation
from inference. Never invent clicks, keystrokes, coordinates, values, UI targets, patient/plan
identity, or clinical rationale. If evidence is insufficient, use null and unknown_action. The three
images are labeled before, interaction, and after frames for a visually detected candidate event.
The primitive action may be unknown even when the visible state transition and workflow stage are
clear. In that case, keep primitive_action_type=unknown_action but describe the directly observed
transition in semantic_action, such as a dialog opening, a selection changing, or a workspace
changing. Describe the visible workflow operation, not its clinical purpose. A patient or plan
context change must be reported only as anonymous context_transition=new; never transcribe an
identifier. Do not put identifying screen text in any output field. Return one JSON object and no
markdown."""


def event_prompt(event: CandidateEvent) -> str:
    contract: dict[str, object] = {
        "primitive_action_type": "one configured primitive action; unknown_action is valid",
        "ui_target": None,
        "application": None,
        "workspace": None,
        "visible_dialog": None,
        "selected_object": None,
        "semantic_action": None,
        "high_level_summary": None,
        "episode_label": f"one of {WORKFLOW_STAGE_LABELS}",
        "context_transition": "same, new, or unknown",
        "confidence": None,
        "alternative_interpretations": [],
    }
    observed = {
        "event_id": event.event_id,
        "start_time_seconds": event.start_time_seconds,
        "interaction_time_seconds": event.interaction_time_seconds,
        "end_time_seconds": event.end_time_seconds,
        "detection_reasons": event.detection_reasons,
        "changed_region_normalized": (
            event.strongest_changed_region.model_dump(mode="json")
            if event.strongest_changed_region is not None
            else None
        ),
    }
    return (
        "Analyze this candidate event. The images following this text are in temporal order.\n"
        "Use the workflow stage label only when visible UI evidence supports it; otherwise use "
        "unknown_stage. Always return a stage label. A screen change does not by itself prove a "
        "click or typed input, but it can support a literal description of the state transition. "
        "When a transition is visible, populate semantic_action even if primitive_action_type is "
        "unknown_action. Use high_level_summary only for a supported workflow-stage summary.\n"
        f"Measured event metadata: {json.dumps(observed, sort_keys=True)}\n"
        f"Return this JSON contract: {json.dumps(contract, sort_keys=True)}"
    )
