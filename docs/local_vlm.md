# Local VLM runbook

This project uses a localhost-only OpenAI-compatible API. The current Windows reference setup is
[Ollama](https://docs.ollama.com/windows) with
[`qwen3-vl:4b-instruct`](https://ollama.com/library/qwen3-vl:4b-instruct). Ollama documents native
Windows NVIDIA support and serves its API at `http://localhost:11434`; its OpenAI-compatible chat
endpoint accepts image content. Qwen3-VL is selected for its GUI and OCR capabilities, not because
it has been validated on Eclipse.

## Install and verify

Run setup while network access is allowed:

```powershell
winget install --id Ollama.Ollama --exact
ollama pull qwen3-vl:4b-instruct
ollama list
uv run eclipse-trajectory vlm-status --model qwen3-vl:4b-instruct
```

The 4B Q4 model is about 3.3 GB and is the recommended first pass for an 8 GB GPU. A larger model
may improve fine UI recognition, but must be benchmarked rather than assumed to be better. Record
the exact digest reported by `ollama list` with each experiment.

Do not use a model name ending in `-cloud`. Model downloads contact the model registry, but the
project sends recording evidence only to a loopback address and rejects redirects. Keep Ollama and
the project output on approved storage; model responses and extracted images can contain protected
health information.

## Analyze a session

Start by probing one five-second window. This is the preferred way to iterate on prompts and model
choice because it does not update the active timeline:

```powershell
uv run eclipse-trajectory probe-vlm output/session_<hash> `
  --scope window `
  --window-index 4
```

Compare the same window's individual frames:

```powershell
uv run eclipse-trajectory probe-vlm output/session_<hash> `
  --scope frame `
  --window-index 4 `
  --frame-role before
uv run eclipse-trajectory probe-vlm output/session_<hash> `
  --scope frame `
  --window-index 4 `
  --frame-role interaction
uv run eclipse-trajectory probe-vlm output/session_<hash> `
  --scope frame `
  --window-index 4 `
  --frame-role after
```

Each validated result is appended to `vlm_probes.jsonl` with the source window, evidence paths,
exact model digest, prompt version, raw response, and privacy-filtered normalized output. The CLI
prints only the stage, confidence, and whether a transition was found. Treat self-reported model
confidence as uncalibrated.

Once a probe is useful, start full event inference with one event:

```powershell
uv run eclipse-trajectory infer-actions output/session_<hash> `
  --backend local-openai-compatible `
  --model qwen3-vl:4b-instruct `
  --max-events 1
```

The command reports progress counts only and never prints visible screen text. A partial run appends
its validated response to `model_outputs.jsonl`, while leaving the active `actions.jsonl` and
timeline unchanged. Finish or resume all remaining events with:

```powershell
uv run eclipse-trajectory infer-actions output/session_<hash> `
  --backend local-openai-compatible `
  --model qwen3-vl:4b-instruct
uv run eclipse-trajectory review output/session_<hash>
```

When all events are complete, the pipeline atomically activates the new actions and rebuilds
`episodes.jsonl`, `session.json`, `timeline.html`, and manifest provenance. Each episode label is a
visible-workflow stage such as workspace navigation, structure review, parameter editing,
optimization, dose review, or plan evaluation. `unknown_stage` remains valid when the screenshots
do not support a stronger conclusion.

## Troubleshooting

- `could not list models`: start Ollama and rerun `vlm-status`.
- `model ... is not loaded`: run `ollama pull qwen3-vl:4b-instruct`, then check `ollama list`.
- A request times out: rerun the inference command; completed events are reused. Close other GPU
  workloads or try `qwen3-vl:2b` if repeated timeouts or out-of-memory errors occur.
- Poor small-text recognition: keep the existing 1280-pixel evidence setting, inspect the evidence
  timeline, and evaluate targeted crops before moving to a larger model.
- Too many `unknown_action` results: inspect whether the before/interaction/after frames actually
  bracket the operation. This is usually an event/evidence problem, not a synthesis problem.

Local VLM output is an unreviewed research annotation. It must not be treated as clinical ground
truth without qualified review and Eclipse-specific validation.
