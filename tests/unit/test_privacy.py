from __future__ import annotations

from eclipse_trajectory.privacy.redact import (
    suppress_likely_identifiers,
    suppress_probe_identifiers,
)
from eclipse_trajectory.schemas import VLMNormalizedOutput, VLMProbeOutput


def test_identifier_target_suppresses_values() -> None:
    output = VLMNormalizedOutput(
        primitive_action_type="type_text",
        ui_target="patient_id",
        typed_text="synthetic-123",
        visible_value_after="synthetic-123",
        low_level_instruction="Set patient ID: synthetic-123",
    )
    redacted = suppress_likely_identifiers(output)
    assert redacted.typed_text is None
    assert redacted.visible_value_after is None
    assert "synthetic-123" not in (redacted.low_level_instruction or "")


def test_probe_suppresses_course_and_plan_identifiers() -> None:
    output = VLMProbeOutput(
        scope="window",
        observation="Course C3 selected, then Plan1 opened.",
        visible_transition="Available courses changed from C1 to C3.",
        inferred_user_activity="User selected course C3.",
        workflow_stage="context_selection",
        visible_workspace="Select Course",
        confidence=0.9,
        uncertainties=[],
    )

    redacted = suppress_probe_identifiers(output)

    combined = " ".join(
        item
        for item in (
            redacted.observation,
            redacted.visible_transition,
            redacted.inferred_user_activity,
        )
        if item
    )
    assert "C1" not in combined
    assert "C3" not in combined
    assert "Plan1" not in combined
    assert "[REDACTED_IDENTIFIER]" in combined
