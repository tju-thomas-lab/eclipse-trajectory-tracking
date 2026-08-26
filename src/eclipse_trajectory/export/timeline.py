from __future__ import annotations

import html
import json
from pathlib import Path

from eclipse_trajectory.evaluation import (
    ActionComparison,
    TimelineEvaluation,
    accepted_workflow_stages,
    evaluate_actions,
)
from eclipse_trajectory.schemas import (
    ActionRecord,
    CandidateEvent,
    EvidenceRef,
    ImportedActionAnnotation,
    ImportedAnnotationBundle,
    WindowRecord,
)
from eclipse_trajectory.util import read_jsonl

REFERENCE_FILENAME = "visual_reference_annotations.json"


def write_timeline(
    session_dir: Path,
    actions: list[ActionRecord],
    reference_bundle: ImportedAnnotationBundle | None = None,
) -> Path:
    reference_bundle = reference_bundle or _load_reference_bundle(session_dir)
    evaluation = evaluate_actions(actions, reference_bundle) if reference_bundle else None
    source_evidence = _load_source_evidence(session_dir) if reference_bundle else {}

    summary = _session_summary(session_dir)
    if evaluation and reference_bundle:
        report_html = _evaluation_report(evaluation, reference_bundle, source_evidence)
        title = "Eclipse model evaluation"
        introduction = (
            "Model predictions are compared with a complete visual-reference review of the "
            "recording. Use Problems or Missed reference to focus the review."
        )
    else:
        cards = "\n".join(_action_card(action) for action in actions)
        if not cards:
            cards = '<p class="empty">No candidate visual-change events crossed the threshold.</p>'
        summary_html = (
            '<section class="session-summary"><h2>Executive summary</h2>'
            f"<p>{html.escape(summary)}</p></section>"
            if summary
            else ""
        )
        report_html = f"{summary_html}{cards}"
        title = "Eclipse trajectory timeline"
        introduction = (
            "No visual-reference bundle is loaded. Automated labels remain unreviewed until "
            "accepted by a qualified reviewer."
        )

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root{{--bg:#0d1219;--card:#17202b;--panel:#111923;--text:#eef3f8;--muted:#a8b4c2;--line:#2d3b4b;--accent:#6bd5ca;--warn:#ffd174;--good:#72d899;--bad:#ff8d8d;--info:#82b8ff}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,sans-serif}}
header,main{{max-width:1240px;margin:auto;padding:24px}} header{{border-bottom:1px solid var(--line)}} h1,h2,h3{{line-height:1.2}}
.warning{{color:var(--warn)}} .subtle,.detail,.empty,.session-summary{{color:var(--muted)}}
.reference-warning{{background:#2c2719;border:1px solid #6b5927;border-radius:10px;padding:14px 16px;margin-top:18px}}
.score-grid{{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px;margin:20px 0}}
.score{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}}
.score strong{{display:block;font-size:1.55rem;font-variant-numeric:tabular-nums}} .score small{{color:var(--muted)}}
.score .rate{{font-size:.8rem;margin-left:4px;color:var(--muted)}}
.metric-note{{font-size:.9rem;color:var(--muted);margin-top:-8px}}
.controls{{display:flex;gap:8px;flex-wrap:wrap;position:sticky;top:0;z-index:5;background:rgba(13,18,25,.96);padding:12px 0;border-bottom:1px solid var(--line)}}
button{{appearance:none;background:#1d2936;color:var(--text);border:1px solid #3a4b5d;border-radius:999px;padding:7px 13px;cursor:pointer}}
button.active{{background:var(--accent);color:#07100f;border-color:var(--accent);font-weight:700}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin:18px 0}}
.card.problem{{border-left:5px solid var(--bad)}} .card.matched{{border-left:5px solid var(--good)}} .card.missed{{border-left:5px solid var(--warn)}}
.meta{{color:var(--muted);font-variant-numeric:tabular-nums;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}}
.comparison-grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:14px;min-width:0}} .panel h3{{margin-top:0}}
.reference-list{{margin:0;padding-left:20px}} .reference-list li+li{{margin-top:14px;padding-top:14px;border-top:1px solid var(--line)}}
.label-row{{display:flex;gap:7px;flex-wrap:wrap;margin:8px 0}} .pill{{display:inline-block;border-radius:999px;padding:3px 9px;background:#243242;color:var(--info);font-size:.84rem}}
.pill.good{{background:#183326;color:var(--good)}} .pill.bad{{background:#3a2225;color:var(--bad)}} .pill.warn{{background:#3a311b;color:var(--warn)}}
.semantic{{margin:.65rem 0 0}} .frames{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:14px}}
figure{{margin:0}} img{{display:block;width:100%;height:auto;border-radius:6px}} figcaption{{color:var(--muted);font-size:.84rem;margin-top:4px}}
.section-heading{{margin-top:36px}} .status-title{{margin:.55rem 0}} .hidden{{display:none!important}}
code{{color:#bfdbff}} @media(max-width:950px){{.score-grid{{grid-template-columns:repeat(3,1fr)}}}}
@media(max-width:700px){{.comparison-grid,.frames{{grid-template-columns:1fr}}.score-grid{{grid-template-columns:repeat(2,1fr)}}}}
</style></head><body><header><h1>{html.escape(title)}</h1>
<p class="warning">Local research artifact—screenshots may contain Protected Health Information.</p>
<p>{html.escape(introduction)}</p>
</header><main>{report_html}</main>
<script>
document.querySelectorAll('[data-filter]').forEach(button => button.addEventListener('click', () => {{
  document.querySelectorAll('[data-filter]').forEach(item => item.classList.remove('active'));
  button.classList.add('active');
  const selected = button.dataset.filter;
  document.querySelectorAll('[data-tags]').forEach(card => {{
    const tags = (card.dataset.tags || '').split(' ');
    card.classList.toggle('hidden', selected !== 'all' && !tags.includes(selected));
  }});
}}));
</script></body></html>"""
    destination = session_dir / "timeline.html"
    destination.write_text(document, encoding="utf-8", newline="\n")
    return destination


def _evaluation_report(
    evaluation: TimelineEvaluation,
    bundle: ImportedAnnotationBundle,
    source_evidence: dict[tuple[str, str], list[EvidenceRef]],
) -> str:
    metrics = "".join(
        (
            _score(
                evaluation.covered_reference_count,
                evaluation.reference_count,
                "Reference coverage",
            ),
            _score(
                evaluation.primitive_correct_count,
                evaluation.prediction_count,
                "Primitive exact",
            ),
            _score(
                evaluation.stage_correct_count,
                evaluation.prediction_count,
                "Workflow stage",
            ),
            _score(
                evaluation.semantic_present_count,
                evaluation.prediction_count,
                "Semantic supplied",
            ),
            _score(
                evaluation.unknown_primitive_count,
                evaluation.prediction_count,
                "Unknown primitive",
            ),
            _score(
                len(evaluation.missed_references),
                evaluation.reference_count,
                "Missed reference",
            ),
        )
    )
    comparison_cards = "\n".join(_comparison_card(item) for item in evaluation.comparisons)
    missed_cards = "\n".join(
        _missed_reference_card(item, source_evidence) for item in evaluation.missed_references
    )
    if not missed_cards:
        missed_cards = '<p class="empty">Every visual-reference event aligned to a model event.</p>'
    limitations = "".join(f"<li>{html.escape(item)}</li>" for item in bundle.limitations)
    return f"""
<section class="reference-warning">
<strong>Draft visual reference—not adjudicated clinical ground truth.</strong>
These labels were produced by full-recording visual review and require acceptance or correction by a qualified Eclipse reviewer.
</section>
<section><h2>At a glance</h2><div class="score-grid">{metrics}</div>
<p class="metric-note">Reference coverage asks whether a model candidate event represented the visual event. Primitive and workflow-stage scores compare labels. “Semantic supplied” measures coverage only, not semantic correctness.</p></section>
<section class="session-summary"><h2>Visual-reference summary</h2><p>{html.escape(bundle.executive_summary)}</p>
<details><summary>Review limitations</summary><ul>{limitations}</ul></details></section>
<nav class="controls" aria-label="Timeline filters">
<button class="active" data-filter="all">All</button>
<button data-filter="problem">Problems</button>
<button data-filter="model">Model events</button>
<button data-filter="matched">Matched labels</button>
<button data-filter="missed">Missed reference</button>
</nav>
<section><h2 class="section-heading">Model events compared with visual reference</h2>{comparison_cards}</section>
<section><h2 class="section-heading">Reference events missed by the model event stream</h2>{missed_cards}</section>
"""


def _score(value: int, total: int, label: str) -> str:
    percent = round(100.0 * value / total) if total else 0
    return (
        '<div class="score"><strong>'
        f'{value}/{total}<span class="rate">{percent}%</span></strong>'
        f"<small>{html.escape(label)}</small></div>"
    )


def _comparison_card(comparison: ActionComparison) -> str:
    action = comparison.action
    stage = action.episode_label or "unknown_stage"
    semantic = action.semantic_action.description or "Semantic action not identified."
    expected_primitives = sorted(
        {item.output.primitive_action_type for item in comparison.references}
    )
    expected_stages = sorted(
        {stage for item in comparison.references for stage in accepted_workflow_stages(item)}
    )
    primitive_badge = _match_badge("primitive", comparison.primitive_match)
    stage_badge = _match_badge("stage", comparison.stage_match)
    references = "".join(_reference_list_item(item) for item in comparison.references)
    if not references:
        references = "<li>No visual-reference action aligned to this model event.</li>"
    label_match = comparison.label_match
    css_status = "matched" if label_match else "problem"
    title = "Labels match" if label_match else "Interpretation needs review"
    tags = "model matched" if label_match else "model problem"
    if action.primitive_action.type == "unknown_action" or not comparison.semantic_present:
        tags += " unknown"
    figures = _frame_figures(action.evidence.frames)
    expected_primitive_text = ", ".join(expected_primitives) or "none"
    expected_stage_text = ", ".join(expected_stages) or "none"
    return f"""
<article class="card {css_status}" data-tags="{tags}" id="{html.escape(action.action_id)}">
<div class="meta"><span>{action.start_time_seconds:.3f}s–{action.end_time_seconds:.3f}s · {html.escape(action.action_id)}</span><span>{html.escape(title)}</span></div>
<div class="comparison-grid">
<section class="panel"><h3>Model prediction</h3>
<div class="label-row"><span class="pill">primitive: {html.escape(action.primitive_action.type)}</span><span class="pill">stage: {html.escape(stage)}</span></div>
<div class="label-row">{primitive_badge}{stage_badge}</div>
<p class="semantic">{html.escape(semantic)}</p>
<p class="subtle">Expected primitive: {html.escape(expected_primitive_text)}<br>Accepted stage: {html.escape(expected_stage_text)}</p>
</section>
<section class="panel"><h3>Visual reference</h3><ol class="reference-list">{references}</ol></section>
</div><div class="frames">{figures}</div></article>
"""


def _match_badge(label: str, matched: bool) -> str:
    css = "good" if matched else "bad"
    state = "match" if matched else "mismatch"
    return f'<span class="pill {css}">{html.escape(label)}: {state}</span>'


def _reference_list_item(annotation: ImportedActionAnnotation) -> str:
    output = annotation.output
    description = output.semantic_action or "Visible action not semantically identified."
    instruction = output.low_level_instruction or "No low-level reference instruction."
    stages = ", ".join(accepted_workflow_stages(annotation))
    return (
        f'<li><div class="meta">{annotation.start_time_seconds:.3f}s–'
        f"{annotation.end_time_seconds:.3f}s · {html.escape(annotation.annotation_id)}</div>"
        f'<div class="label-row"><span class="pill good">primitive: '
        f"{html.escape(output.primitive_action_type)}</span>"
        f'<span class="pill good">accepted stage: {html.escape(stages)}</span></div>'
        f"<strong>{html.escape(description)}</strong>"
        f'<p class="subtle">{html.escape(instruction)}</p></li>'
    )


def _missed_reference_card(
    annotation: ImportedActionAnnotation,
    source_evidence: dict[tuple[str, str], list[EvidenceRef]],
) -> str:
    output = annotation.output
    description = output.semantic_action or "Visible action not semantically identified."
    frames = _reference_frames(annotation, source_evidence)
    figures = _frame_figures(frames)
    stages = ", ".join(accepted_workflow_stages(annotation))
    return f"""
<article class="card missed" data-tags="missed problem" id="{html.escape(annotation.annotation_id)}">
<div class="meta"><span>{annotation.start_time_seconds:.3f}s–{annotation.end_time_seconds:.3f}s · {html.escape(annotation.annotation_id)}</span><span>No aligned model event</span></div>
<h3 class="status-title">{html.escape(description)}</h3>
<div class="label-row"><span class="pill warn">primitive: {html.escape(output.primitive_action_type)}</span><span class="pill warn">accepted stage: {html.escape(stages)}</span></div>
<p class="subtle">{html.escape(output.low_level_instruction or "No low-level reference instruction.")}</p>
<div class="frames">{figures}</div></article>
"""


def _frame_figures(frames: list[EvidenceRef]) -> str:
    figures = []
    for frame in frames[:3]:
        figures.append(
            f'<figure><img loading="lazy" src="{html.escape(frame.path)}" '
            f'alt="{html.escape(frame.role)} evidence"><figcaption>{html.escape(frame.role)} · '
            f"{frame.actual_timestamp_seconds:.3f}s</figcaption></figure>"
        )
    return "".join(figures)


def _reference_frames(
    annotation: ImportedActionAnnotation,
    source_evidence: dict[tuple[str, str], list[EvidenceRef]],
) -> list[EvidenceRef]:
    result: list[EvidenceRef] = []
    seen: set[tuple[str, str]] = set()
    for source in annotation.source_refs:
        for frame in source_evidence.get((source.record_type, source.record_id), []):
            key = (frame.frame_id, frame.role)
            if frame.role in source.evidence_roles and key not in seen:
                result.append(frame)
                seen.add(key)
    return result


def _load_reference_bundle(session_dir: Path) -> ImportedAnnotationBundle | None:
    path = session_dir / REFERENCE_FILENAME
    if not path.exists():
        return None
    bundle = ImportedAnnotationBundle.model_validate_json(path.read_text(encoding="utf-8"))
    if bundle.session_id != session_dir.name:
        raise ValueError(
            f"Reference session_id {bundle.session_id!r} does not match {session_dir.name!r}"
        )
    return bundle


def _load_source_evidence(
    session_dir: Path,
) -> dict[tuple[str, str], list[EvidenceRef]]:
    result: dict[tuple[str, str], list[EvidenceRef]] = {}
    event_path = session_dir / "candidate_events.jsonl"
    if event_path.exists():
        for row in read_jsonl(event_path):
            event = CandidateEvent.model_validate(row)
            result[("event", event.event_id)] = event.evidence
    window_path = session_dir / "windows.jsonl"
    if window_path.exists():
        for row in read_jsonl(window_path):
            window = WindowRecord.model_validate(row)
            result[("window", window.window_id)] = window.evidence
    return result


def _session_summary(session_dir: Path) -> str | None:
    session_path = session_dir / "session.json"
    if not session_path.exists():
        return None
    summary = json.loads(session_path.read_text(encoding="utf-8")).get("executive_summary")
    return summary if isinstance(summary, str) and summary else None


def _action_card(action: ActionRecord) -> str:
    title = action.low_level_instruction or "Visible state change; operation unknown."
    figures = _frame_figures(action.evidence.frames)
    semantic = action.semantic_action.description or "Semantic action not identified."
    summary = action.high_level_summary or "No high-level summary."
    confidence = action.primitive_action.confidence
    confidence_text = (
        f"confidence: {confidence:.2f}" if confidence is not None else "confidence: unknown"
    )
    detail = (
        f"{html.escape(semantic)}<br>{html.escape(summary)}<br>"
        f"Episode: {html.escape(action.episode_label or 'unknown_episode')} · {confidence_text}"
    )
    return (
        f'<article class="card" id="{html.escape(action.action_id)}">'
        f'<div class="meta">{action.start_time_seconds:.3f}s–{action.end_time_seconds:.3f}s · '
        f"{html.escape(action.action_id)}</div><h2>{html.escape(title)}</h2>"
        f'<div class="pill">{html.escape(action.primitive_action.type)}</div>'
        f'<p class="detail">{detail}</p>'
        f'<div class="frames">{figures}</div></article>'
    )
