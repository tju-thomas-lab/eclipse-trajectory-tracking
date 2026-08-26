from __future__ import annotations

from pathlib import Path

from eclipse_trajectory.evaluation import evaluate_actions
from eclipse_trajectory.export.timeline import write_timeline
from eclipse_trajectory.schemas import (
    ActionEvidence,
    ActionRecord,
    ImportedAnnotationBundle,
    PrimitiveAction,
    SemanticAction,
)


def _action(
    action_id: str,
    event_id: str,
    start: float,
    end: float,
    primitive: str,
    stage: str,
    semantic: str | None,
) -> ActionRecord:
    return ActionRecord(
        session_id="session_test",
        action_id=action_id,
        source_event_id=event_id,
        start_time_seconds=start,
        end_time_seconds=end,
        primitive_action=PrimitiveAction(type=primitive),  # type: ignore[arg-type]
        semantic_action=SemanticAction(description=semantic),
        low_level_instruction=None,
        episode_label=stage,
        evidence=ActionEvidence(frames=[], changed_regions=[], inference_sources=[]),
        field_sources={},
        model_provenance={},
        ontology_version="0.1.0",
    )


def _bundle() -> ImportedAnnotationBundle:
    return ImportedAnnotationBundle.model_validate(
        {
            "session_id": "session_test",
            "generator_label": "test visual reference",
            "executive_summary": "Visible test operations.",
            "actions": [
                {
                    "annotation_id": "reference_000000",
                    "start_time_seconds": 1.0,
                    "end_time_seconds": 2.0,
                    "source_refs": [{"record_type": "event", "record_id": "event_0"}],
                    "output": {
                        "primitive_action_type": "select",
                        "semantic_action": "Changed workspace.",
                        "episode_label": "application_navigation",
                    },
                },
                {
                    "annotation_id": "reference_000001",
                    "start_time_seconds": 3.0,
                    "end_time_seconds": 4.0,
                    "source_refs": [{"record_type": "window", "record_id": "window_0"}],
                    "output": {
                        "primitive_action_type": "open",
                        "semantic_action": "Opened field properties.",
                        "episode_label": "field_configuration",
                    },
                },
                {
                    "annotation_id": "reference_000002",
                    "start_time_seconds": 5.0,
                    "end_time_seconds": 6.0,
                    "source_refs": [{"record_type": "window", "record_id": "window_1"}],
                    "output": {
                        "primitive_action_type": "wait",
                        "semantic_action": "Waited for a visible operation.",
                        "episode_label": "waiting_or_progress",
                    },
                },
            ],
        }
    )


def test_evaluation_matches_event_then_temporal_reference() -> None:
    actions = [
        _action("action_0", "event_0", 1.0, 2.0, "select", "workspace_navigation", "Moved."),
        _action("action_1", "event_1", 3.0, 4.0, "unknown_action", "unknown_stage", None),
    ]

    result = evaluate_actions(actions, _bundle())

    assert result.covered_reference_count == 2
    assert [item.annotation_id for item in result.missed_references] == ["reference_000002"]
    assert result.primitive_correct_count == 1
    assert result.stage_correct_count == 1
    assert result.semantic_present_count == 1
    assert result.unknown_primitive_count == 1


def test_timeline_renders_comparison_and_filters(tmp_path: Path) -> None:
    session = tmp_path / "session_test"
    session.mkdir()
    actions = [_action("action_0", "event_0", 1.0, 2.0, "select", "workspace_navigation", "Moved.")]

    destination = write_timeline(session, actions, _bundle())
    report = destination.read_text(encoding="utf-8")

    assert "Eclipse model evaluation" in report
    assert "Draft visual reference" in report
    assert "Missed reference" in report
    assert "Changed workspace." in report
    assert 'data-filter="problem"' in report
