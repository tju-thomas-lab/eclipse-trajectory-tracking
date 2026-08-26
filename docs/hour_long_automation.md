# Automated processing for hour-long planning recordings

## Product flow

The production entry point should be one operation:

```powershell
eclipse-trajectory process-training INPUT_VIDEO --profile eclipse-planning
```

The command should hash and register the video, enqueue a resumable local job, and return the job
and output paths immediately. A watch-folder service can call the same job API when a new recording
is dropped into an approved input directory.

```text
video drop
  -> ingest and privacy gate
  -> visual/cursor indexing
  -> adaptive event segmentation
  -> short-clip interpretation
  -> workflow-state reconciliation
  -> task/curriculum synthesis
  -> review queue
  -> training web app
```

The existing stage markers and content hashes are the right foundation. Production orchestration
adds a small SQLite job database, one GPU inference queue, progress events, cancellation, retry, and
an immutable artifact manifest. Authentication and multi-user administration can remain separate.

## Why fixed five-second inference will not scale

At a 2.5-second stride, an hour produces roughly 1,440 overlapping windows. Calling a VLM on every
window repeats nearly identical screens, spends most inference time on idle or typing states, and
still loses long-range workflow context. The five-second window remains valuable as evidence, but
it should be created around detected interactions rather than used as the unit of the entire job.

Use three temporal levels instead:

1. **State scan:** sample the whole recording cheaply at 1–2 fps to identify application, workspace,
   dialogs, major screen changes, waiting, and long stable periods.
2. **Interaction clips:** use cursor activity, localized visual change, text-field changes, menu
   transitions, and keyboard bursts to create variable clips with a short before/after margin.
3. **Workflow episodes:** reconcile interaction clips into plan creation, field configuration,
   MLC shaping, calculation, evaluation, review, and other open-ended stages.

Only interaction clips and uncertain state transitions need detailed VLM analysis. Stable spans can
be represented by state persistence or waiting records.

## Cursor evidence

For new captures, record a synchronized cursor sidecar whenever policy permits:

```json
{"timestamp_seconds":65.523,"x":0.243,"y":0.469,"visible":true,"event":"left_down"}
```

Coordinates are normalized to the captured frame. Movement samples can be reduced to trajectory
keyframes plus button-down/up events. The training player interpolates between points and renders a
high-contrast ring on button events. This provides exact, accessible guidance without modifying the
clinical source recording.

If a cursor is visibly encoded in an existing recording, an offline detector can produce the same
sidecar using cursor-template matching, temporal continuity, and click-state cues. Missing or
low-confidence spans remain blank. If the recorder did not encode the cursor, the real path cannot
be reconstructed from the MP4; UI-change regions must not be relabeled as pointer positions.

## Stateful local-model analysis

Each detailed model request should receive:

- a short ordered clip or selected frames;
- the last confirmed application/workspace/dialog state;
- a compact table of plan objects and values already established;
- the previous two or three confirmed actions;
- the allowed workflow vocabulary plus an explicit `other_or_unknown` route;
- cursor location/click evidence when present;
- OCR/UI text restricted to the relevant region.

The response should describe observation, operation, target, visible before/after state, and evidence
locations. A deterministic reconciler then applies state changes, detects contradictions, merges
duplicates, and requests review for novel or inconsistent transitions.

Do not put an hour of prior captions into the prompt. Persist structured state such as:

```json
{
  "stage": "field_configuration",
  "plan": {"target": "Breast_R", "machine": "TJUC2013"},
  "fields": [{"id": "1", "technique": "STATIC", "energy": "6X", "gantry": 230.4}],
  "visible_dialog": null
}
```

Episode summaries can be produced after each planning stage. The session summary and curriculum are
generated from those confirmed episode records, not directly from raw frames.

## How the current workflow description helps

The current plan-creation-through-opposing-field description is valuable as:

- an Eclipse vocabulary for dialogs, objects, fields, MLCs, values, and state transitions;
- a workflow prior that suggests likely next states and useful evidence regions;
- an example curriculum showing how atomic actions combine into teachable tasks;
- a contradiction detector when required objects or verification states are absent;
- a prompt-routing signal for specialized plan, field, MLC, calculation, or evaluation analyzers.

It must not become a rigid template. Hour-long cases may include different techniques, energies,
machines, targets, multiple fields, optimization loops, corrections, copied plans, interruptions,
and branches not present in this recording. The analyzer should use the workflow as a probabilistic
map, preserve novel actions, and never force an observed sequence into the sample pathway.

## Review and curriculum layers

Keep three records separate:

1. **Evidence:** immutable frames, clips, cursor points, OCR regions, hashes, and timing.
2. **Approved workflow:** reviewed actions, values, states, and episode boundaries.
3. **Curriculum:** learner task grouping, purpose, prerequisites, instructions, checks, coaching, and
   verified visual hotspots.

This separation lets the same approved workflow produce an audit timeline, concise SOP, animated
lesson, and point-of-work reference without asking the VLM to write final training content in one
pass.

## Smallest next implementation milestone

1. Add the background `process-training` job wrapper around the current resumable stages.
2. Add `cursor_track.jsonl` as an optional artifact and animate it in the training player.
3. Replace all-window inference with an adaptive event queue on a 10–15 minute validation video.
4. Persist a compact workflow state after every approved action.
5. Measure event coverage, model calls per minute, reviewer corrections, and total processing time.

That milestone tests the architecture needed for an hour-long recording without first building
authentication, administration, analytics, or a distributed worker system.
