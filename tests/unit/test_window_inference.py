from __future__ import annotations

from eclipse_trajectory.pipeline import _window_model_action
from eclipse_trajectory.schemas import EvidenceRef, VLMProbeOutput, WindowRecord


def test_window_output_becomes_semantic_action_without_inventing_primitive() -> None:
    evidence = EvidenceRef(
        role="after",
        frame_id="frame_after",
        path="evidence/after.jpg",
        sha256="0" * 64,
        requested_timestamp_seconds=5.0,
        actual_timestamp_seconds=5.0,
        media_type="image/jpeg",
    )
    window = WindowRecord(
        session_id="session_test",
        window_id="window_000000",
        start_time_seconds=0.0,
        end_time_seconds=5.0,
        max_change_score=0.2,
        mean_change_score=0.1,
        candidate=True,
        detection_reasons=["visible_change"],
        strongest_changed_region=None,
        evidence=[evidence],
    )
    output = VLMProbeOutput(
        scope="window",
        observation="A plan-details dialog is visible.",
        visible_transition="Course selection changed to plan details.",
        inferred_user_activity="The user advanced to plan details.",
        workflow_stage="plan_parameter_editing",
        visible_workspace="Plan Details",
        confidence=0.9,
        uncertainties=["The exact input method is not visible."],
    )

    action = _window_model_action(0, window, output, {"model": "test-vlm"})

    assert action.source_event_id is None
    assert action.source_window_ids == ["window_000000"]
    assert action.primitive_action.type == "unknown_action"
    assert action.semantic_action.description == "Course selection changed to plan details."
    assert action.episode_label == "plan_parameter_editing"
    assert action.high_level_summary == "The user advanced to plan details."
