from __future__ import annotations

import re

from eclipse_trajectory.schemas import VLMNormalizedOutput, VLMProbeOutput

_LABELED_IDENTIFIER = re.compile(
    r"(?i)\b(patient\s*(?:name|id)|mrn|medical\s+record(?:\s+number)?)\s*[:#=]\s*[^,;.\n]+"
)
_IDENTIFIER_TARGET = re.compile(r"(?i)\b(patient[_ ]?(?:name|id)|mrn|medical[_ ]?record)\b")
_CONTEXT_IDENTIFIER = re.compile(
    r"(?i)(?:(?<=\bplan)|(?<=\bcourse)|(?<=\bfield))\s*(?:id\s*)?[:#=]?\s*[a-z]*\d[\w.-]*\b|\bc\d+\b"
)


def _redact_text(value: str) -> str:
    value = _LABELED_IDENTIFIER.sub(r"\1: [REDACTED_IDENTIFIER]", value)
    return _CONTEXT_IDENTIFIER.sub(" [REDACTED_IDENTIFIER]", value)


def suppress_likely_identifiers(output: VLMNormalizedOutput) -> VLMNormalizedOutput:
    values = output.model_dump(mode="python")
    for field in (
        "ui_target",
        "application",
        "workspace",
        "visible_dialog",
        "selected_object",
        "semantic_action",
        "visible_value_before",
        "visible_value_after",
        "low_level_instruction",
        "high_level_summary",
    ):
        value = values.get(field)
        if isinstance(value, str):
            values[field] = _redact_text(value)
    target = values.get("ui_target")
    if isinstance(target, str) and _IDENTIFIER_TARGET.search(target):
        values["typed_text"] = None
        values["visible_value_before"] = None
        values["visible_value_after"] = None
    return VLMNormalizedOutput.model_validate(values)


def suppress_probe_identifiers(output: VLMProbeOutput) -> VLMProbeOutput:
    values = output.model_dump(mode="python")
    for field in (
        "observation",
        "visible_transition",
        "inferred_user_activity",
        "visible_workspace",
    ):
        value = values.get(field)
        if isinstance(value, str):
            values[field] = _redact_text(value)
    values["uncertainties"] = [_redact_text(item) for item in values["uncertainties"]]
    return VLMProbeOutput.model_validate(values)
