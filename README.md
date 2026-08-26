# Eclipse Trajectory Tracking

Local-first tooling for turning long, silent Varian Eclipse screen recordings into an
evidence-linked dataset that can be interpreted by a **local** multimodal model.

> **Protected health information warning:** recordings, screenshots, model responses, and
> summaries may contain patient identifiers. Keep the input and output directories on approved
> encrypted storage. This project never uploads recordings and accepts inference connections only
> to loopback addresses, but it cannot make an unmanaged workstation compliant by itself.

This software is for retrospective research analysis. It does not control Eclipse, approve plans,
modify patient records, or interact with treatment-delivery systems.

## What works in the first release

- Streams MP4, MKV, and MOV with PyAV; the whole video is never loaded into memory.
- Preserves source timing and records codec, resolution, frame rate, duration, hashes, and config.
- Creates 5-second rolling windows at a configurable 2.5-second stride.
- Measures visual change at a configurable sampling rate and writes `frame_metrics.parquet`.
- Detects event boundaries independently of the rolling windows.
- Extracts before/interaction/after evidence as content-addressed JPEG files shared by all records.
- Emits deterministic `unknown_action` records rather than inventing user actions.
- Creates local-VLM request records and can call an OpenAI-compatible server on localhost only.
- Imports evidence-linked expert/offline-VLM bundles that may reference events and rolling windows.
- Produces JSONL, a session manifest, synthesis placeholders, and a self-contained local timeline.
- Resumes completed stages when the video and configuration hashes match.

The deterministic baseline is an extraction and handoff pipeline, not an expert action recognizer.
Expert semantic labels and workflow summaries require a configured local vision-language model and
human validation before use as ground truth. Eclipse performance has not yet been measured.

## Setup

Python 3.10+ and [`uv`](https://docs.astral.sh/uv/) are recommended. PyAV wheels provide the video
decoding libraries, so a separate system FFmpeg installation is not required.

```powershell
uv sync --extra dev
uv run eclipse-trajectory inspect 2026-08-03_13-57-29.mp4
uv run eclipse-trajectory run 2026-08-03_13-57-29.mp4 --config configs/offline.yaml
```

The run command prints only the generated session directory—never OCR or visible screen text.

## Output layout

```text
output/session_<video-hash>/
├── evidence/                  # content-addressed screenshots
├── stages/                    # resumability markers
├── actions.jsonl              # deterministic or normalized model actions
├── candidate_events.jsonl     # event boundaries independent of windows
├── episodes.jsonl             # episode synthesis output/placeholders
├── evidence_index.jsonl       # requested-to-actual timestamps and image hashes
├── frame_metrics.parquet      # dense, downscaled visual metrics
├── manifest.json              # provenance and preprocessing configuration
├── review_corrections.jsonl   # append-only reviewer layer
├── session.json               # session/executive synthesis output
├── timeline.html              # local evidence browser
├── vlm_requests.jsonl         # portable local-model work queue
└── windows.jsonl              # every overlapping 5-second model window
```

Images are stored once and referenced by relative path. `vlm_requests.jsonl` contains prompts,
timestamps, and image paths rather than duplicated base64 data. The inference command converts
each image to a data URL only in memory for a localhost request.

## Local multimodal inference

On Windows, the tested path is Ollama with `qwen3-vl:4b-instruct`. The 4-bit model is about 3.3 GB
and is the conservative starting point for an 8 GB GPU. Install and download it during an approved
setup phase (the download uses the network, but inference uses the loopback API):

```powershell
winget install --id Ollama.Ollama --exact
ollama pull qwen3-vl:4b-instruct
uv run eclipse-trajectory vlm-status --model qwen3-vl:4b-instruct
```

First process one pending event as a smoke test. Partial inference is cached in
`model_outputs.jsonl`, but does not replace the active actions or timeline:

```powershell
uv run eclipse-trajectory infer-actions output/session_<hash> `
  --backend local-openai-compatible `
  --model qwen3-vl:4b-instruct `
  --max-events 1
```

For prompt/model experiments, probe one extracted five-second window without touching active
results. The matching single-frame probes use that window's before, interaction, or after evidence:

```powershell
uv run eclipse-trajectory probe-vlm output/session_<hash> --scope window --window-index 4
uv run eclipse-trajectory probe-vlm output/session_<hash> `
  --scope frame --window-index 4 --frame-role after
```

Probe responses are appended to `vlm_probes.jsonl`. The command prints stage/confidence metadata,
not visible screen text. A single frame describes state only; it cannot establish what action or
transition occurred.

If that succeeds, omit `--max-events` to resume and finish every candidate event:

```powershell
uv run eclipse-trajectory infer-actions output/session_<hash> `
  --backend local-openai-compatible `
  --model qwen3-vl:4b-instruct
uv run eclipse-trajectory infer-windows output/session_<hash> `
  --model qwen3-vl:4b-instruct
uv run eclipse-trajectory review output/session_<hash>
uv run eclipse-trajectory build-training-app output/session_<hash> INPUT_VIDEO
```

The default endpoint is Ollama's `http://127.0.0.1:11434/v1`. Pass `--endpoint` to use a different
OpenAI-compatible server. A full inference run writes normalized actions, workflow-stage episodes,
the session summary, manifest provenance, and the local HTML timeline. Re-running the same command
resumes from completed event outputs. See [the local VLM runbook](docs/local_vlm.md) for checks,
privacy boundaries, model selection, and troubleshooting.

An offline model or visual annotator can also return one validated JSON bundle. This is useful when
small UI edits are visible in rolling-window evidence but do not create their own candidate event:

```powershell
uv run eclipse-trajectory import-annotations output/session_<hash> annotations.json
```

Each bundle action names its source event/window records, selected evidence roles, normalized VLM
output, and optional structured state before/after. Importing is deterministic and rebuilds
`model_outputs.jsonl`, `actions.jsonl`, episodes, executive summary, manifest, and timeline.
The executive summary and limitations are bound to the exact normalized-action hash, so a later
`synthesize` call preserves them only while the corresponding action set is still active.

Only `localhost`, `127.0.0.1`, and `::1` endpoints are accepted. Raw responses are preserved in
`model_outputs.jsonl`; normalized actions remain separate so provenance is auditable. The baseline
prompt directs the model to return null/unknown when visual evidence is insufficient and to omit
patient/plan identifiers when privacy redaction is enabled.

Useful commands:

```text
eclipse-trajectory inspect INPUT_VIDEO
eclipse-trajectory preprocess INPUT_VIDEO --config configs/offline.yaml
eclipse-trajectory detect SESSION_DIRECTORY
eclipse-trajectory vlm-status --model MODEL
eclipse-trajectory probe-vlm SESSION_DIRECTORY --scope window --window-index INDEX
eclipse-trajectory infer-actions SESSION_DIRECTORY --backend deterministic
eclipse-trajectory infer-windows SESSION_DIRECTORY --model MODEL
eclipse-trajectory import-annotations SESSION_DIRECTORY ANNOTATION_BUNDLE
eclipse-trajectory synthesize SESSION_DIRECTORY
eclipse-trajectory review SESSION_DIRECTORY
eclipse-trajectory build-training-app SESSION_DIRECTORY SOURCE_VIDEO [--destination DIRECTORY]
eclipse-trajectory export SESSION_DIRECTORY --format jsonl
eclipse-trajectory run INPUT_VIDEO --config configs/offline.yaml
```

`review` rebuilds and opens (or prints the path to) the local timeline. When the session contains a
validated `visual_reference_annotations.json` bundle, the timeline becomes a model-versus-reference
report with coverage scores, side-by-side labels, filters, and missed-reference events. The bundle is
read-only reference data: it does not replace `model_outputs.jsonl` or `actions.jsonl`. Reviewer edits
are intentionally not yet implemented in the static baseline; `review_corrections.jsonl` is reserved
as an append-only layer.

`build-training-app` creates a standalone clinical training experience from the approved workflow
record and matching source video. The generated app includes Overview, Watch, Guided practice, and
searchable Reference modes; full-video and per-step playback; instructional focus cues; completion
checks; and embedded local assets. The source-video hash must match the session manifest.
When the session contains a hash-bound `cursor_track.jsonl`, the app also renders its normalized,
time-aligned cursor path and button-down pulses over both full and guided video playback. Record the
cursor at capture time when possible; videos that do not encode cursor pixels cannot yield a real
cursor path after the fact.
See [architecture](docs/architecture.md), [data schema](docs/data_schema.md), [security](docs/security.md),
and [validation](docs/validation.md).

## Development

```powershell
uv run pytest
uv run ruff check .
uv run mypy src
```
