from __future__ import annotations

from dataclasses import dataclass

from eclipse_trajectory.schemas import (
    ActionRecord,
    ImportedActionAnnotation,
    ImportedAnnotationBundle,
)

_STAGE_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "application_navigation": ("workspace_navigation",),
    "aborted_plan_setup": ("context_selection", "plan_parameter_editing"),
    "plan_creation": ("context_selection", "plan_parameter_editing"),
    "field_configuration": ("beam_or_field_setup",),
    "mlc_shaping": ("beam_or_field_setup",),
    "opposing_field_creation": ("beam_or_field_setup",),
}


@dataclass(frozen=True)
class ActionComparison:
    action: ActionRecord
    references: tuple[ImportedActionAnnotation, ...]
    primitive_match: bool
    stage_match: bool
    semantic_present: bool

    @property
    def has_reference(self) -> bool:
        return bool(self.references)

    @property
    def label_match(self) -> bool:
        return self.primitive_match and self.stage_match


@dataclass(frozen=True)
class TimelineEvaluation:
    comparisons: tuple[ActionComparison, ...]
    missed_references: tuple[ImportedActionAnnotation, ...]
    reference_count: int
    covered_reference_count: int
    primitive_correct_count: int
    stage_correct_count: int
    semantic_present_count: int
    unknown_primitive_count: int

    @property
    def prediction_count(self) -> int:
        return len(self.comparisons)


def evaluate_actions(
    actions: list[ActionRecord], bundle: ImportedAnnotationBundle
) -> TimelineEvaluation:
    references = tuple(bundle.actions)
    comparisons: list[ActionComparison] = []
    covered_reference_ids: set[str] = set()

    for action in actions:
        matched = _match_references(action, references)
        covered_reference_ids.update(item.annotation_id for item in matched)
        expected_primitives = {item.output.primitive_action_type for item in matched}
        expected_stages = {stage for item in matched for stage in accepted_workflow_stages(item)}
        semantic = action.semantic_action.description
        comparisons.append(
            ActionComparison(
                action=action,
                references=matched,
                primitive_match=(
                    bool(expected_primitives)
                    and action.primitive_action.type in expected_primitives
                ),
                stage_match=(
                    bool(expected_stages) and (action.episode_label or "") in expected_stages
                ),
                semantic_present=bool(semantic and semantic.strip()),
            )
        )

    missed = tuple(item for item in references if item.annotation_id not in covered_reference_ids)
    return TimelineEvaluation(
        comparisons=tuple(comparisons),
        missed_references=missed,
        reference_count=len(references),
        covered_reference_count=len(covered_reference_ids),
        primitive_correct_count=sum(item.primitive_match for item in comparisons),
        stage_correct_count=sum(item.stage_match for item in comparisons),
        semantic_present_count=sum(item.semantic_present for item in comparisons),
        unknown_primitive_count=sum(
            item.action.primitive_action.type == "unknown_action" for item in comparisons
        ),
    )


def accepted_workflow_stages(annotation: ImportedActionAnnotation) -> tuple[str, ...]:
    label = annotation.output.episode_label or "unknown_stage"
    return _STAGE_EQUIVALENTS.get(label, (label,))


def _match_references(
    action: ActionRecord, references: tuple[ImportedActionAnnotation, ...]
) -> tuple[ImportedActionAnnotation, ...]:
    exact_event_matches = tuple(
        item
        for item in references
        if _overlap_seconds(action, item) > 0.0
        and any(
            source.record_type == "event" and source.record_id == action.source_event_id
            for source in item.source_refs
        )
    )
    if exact_event_matches:
        return exact_event_matches

    duration = max(action.end_time_seconds - action.start_time_seconds, 0.001)
    temporal = tuple(
        item for item in references if _overlap_seconds(action, item) / duration >= 0.25
    )
    if not temporal:
        return ()
    best_ratio = max(_overlap_seconds(action, item) / duration for item in temporal)
    return tuple(
        item for item in temporal if _overlap_seconds(action, item) / duration >= best_ratio - 0.05
    )


def _overlap_seconds(action: ActionRecord, reference: ImportedActionAnnotation) -> float:
    return max(
        0.0,
        min(action.end_time_seconds, reference.end_time_seconds)
        - max(action.start_time_seconds, reference.start_time_seconds),
    )
