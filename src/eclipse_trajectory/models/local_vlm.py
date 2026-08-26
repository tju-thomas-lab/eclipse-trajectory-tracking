from __future__ import annotations

import base64
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from eclipse_trajectory.models.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    WORKFLOW_STAGE_LABELS,
    event_prompt,
)
from eclipse_trajectory.schemas import (
    CandidateEvent,
    EvidenceRef,
    VLMNormalizedOutput,
    VLMProbeOutput,
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


class LocalOpenAICompatibleBackend:
    def __init__(
        self, endpoint: str, model: str, session_dir: Path, timeout_seconds: float = 180.0
    ):
        parsed = urllib.parse.urlsplit(endpoint)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Local VLM endpoint must be an http:// loopback address")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("Credentials are not permitted in the local VLM endpoint URL")
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.session_dir = session_dir
        self.timeout_seconds = timeout_seconds
        self._opener = urllib.request.build_opener(_NoRedirect())
        self.last_raw_text: str | None = None
        self._model_metadata: dict[str, Any] = {}

    @property
    def provenance(self) -> dict[str, object]:
        return {
            "backend": "local_openai_compatible",
            "model": self.model,
            "endpoint_host": urllib.parse.urlsplit(self.endpoint).hostname,
            "prompt_version": PROMPT_VERSION,
            "structured_output": True,
            "checkpoint_revision": self._model_metadata.get("digest"),
            "checkpoint_sha256": self._model_metadata.get("digest"),
            "weight_format": self._model_metadata.get("format"),
            "quantization": self._model_metadata.get("quantization_level"),
            "parameter_size": self._model_metadata.get("parameter_size"),
            "capabilities": self._model_metadata.get("capabilities"),
            "license": None,
            "eclipse_performance": "unknown",
        }

    def available_models(self) -> list[str]:
        request = urllib.request.Request(f"{self.endpoint}/models", method="GET")
        response_data = self._open_json(request, operation="list models", timeout_seconds=15.0)
        data = response_data.get("data")
        if not isinstance(data, list):
            raise RuntimeError("Local VLM model-list response did not contain a data array")
        models: list[str] = []
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                models.append(item["id"])
        return sorted(models)

    def require_model(self) -> list[str]:
        models = self.available_models()
        if self.model not in models:
            available = ", ".join(models) if models else "none"
            raise RuntimeError(
                f"Model {self.model!r} is not loaded by the local VLM server "
                f"(available: {available})"
            )
        self._model_metadata = self._ollama_model_metadata()
        return models

    def _ollama_model_metadata(self) -> dict[str, Any]:
        """Read richer local metadata when the compatible server is Ollama."""
        parsed = urllib.parse.urlsplit(self.endpoint)
        tags_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "/api/tags", "", ""))
        request = urllib.request.Request(tags_url, method="GET")
        try:
            response_data = self._open_json(
                request, operation="read Ollama model metadata", timeout_seconds=5.0
            )
        except RuntimeError:
            return {}
        models = response_data.get("models")
        if not isinstance(models, list):
            return {}
        for item in models:
            if not isinstance(item, dict) or item.get("model") != self.model:
                continue
            details: dict[str, Any] = {}
            if isinstance(item.get("details"), dict):
                details = item["details"]
            capabilities = item.get("capabilities")
            return {
                "digest": item.get("digest"),
                "format": details.get("format"),
                "quantization_level": details.get("quantization_level"),
                "parameter_size": details.get("parameter_size"),
                "capabilities": capabilities if isinstance(capabilities, list) else None,
            }
        return {}

    def infer(self, event: CandidateEvent) -> VLMNormalizedOutput:
        text = self._infer_text(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=event_prompt(event),
            evidence=event.evidence,
            response_schema=_response_schema(),
            schema_name="eclipse_visible_action",
            operation=f"analyze event {event.event_id}",
        )
        return VLMNormalizedOutput.model_validate(_normalize_common_output(text))

    def infer_probe(
        self,
        scope: str,
        system_prompt: str,
        user_prompt: str,
        evidence: list[EvidenceRef],
    ) -> VLMProbeOutput:
        if scope not in {"frame", "window"}:
            raise ValueError("Probe scope must be frame or window")
        text = self._infer_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            evidence=evidence,
            response_schema=_probe_response_schema(scope),
            schema_name="eclipse_visual_probe",
            operation=f"analyze {scope} probe",
        )
        return VLMProbeOutput.model_validate(_normalize_common_output(text))

    def _infer_text(
        self,
        system_prompt: str,
        user_prompt: str,
        evidence: list[EvidenceRef],
        response_schema: dict[str, Any],
        schema_name: str,
        operation: str,
    ) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for item in evidence:
            image_path = (self.session_dir / item.path).resolve()
            if self.session_dir.resolve() not in image_path.parents:
                raise ValueError("Evidence path escaped the session directory")
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"Evidence frame role: {item.role}; "
                        f"timestamp: {item.actual_timestamp_seconds:.3f} seconds."
                    ),
                }
            )
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{item.media_type};base64,{encoded}"},
                }
            )
        payload = {
            "model": self.model,
            "temperature": 0,
            "seed": 0,
            "max_tokens": 1600,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": response_schema,
                },
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        request = urllib.request.Request(
            f"{self.endpoint}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        response_data = self._open_json(
            request, operation=operation, timeout_seconds=self.timeout_seconds
        )
        try:
            text = response_data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "Local VLM response did not contain assistant message content"
            ) from exc
        if not isinstance(text, str):
            raise ValueError("Local VLM response content was not text")
        self.last_raw_text = text
        return text

    def _open_json(
        self, request: urllib.request.Request, operation: str, timeout_seconds: float
    ) -> dict[str, Any]:
        try:
            with self._opener.open(request, timeout=timeout_seconds) as response:
                value = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Local VLM could not {operation}: HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Local VLM could not {operation} at {self.endpoint}; is the server running?"
            ) from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError(
                f"Local VLM returned invalid JSON while trying to {operation}"
            ) from exc
        if not isinstance(value, dict):
            raise RuntimeError(
                f"Local VLM returned a non-object response while trying to {operation}"
            )
        return value


def _response_schema() -> dict[str, Any]:
    model_schema = VLMNormalizedOutput.model_json_schema()
    properties = model_schema.get("properties")
    if not isinstance(properties, dict):
        raise RuntimeError("VLM output schema did not contain object properties")
    fields = [
        "primitive_action_type",
        "ui_target",
        "application",
        "workspace",
        "visible_dialog",
        "selected_object",
        "semantic_action",
        "high_level_summary",
        "episode_label",
        "context_transition",
        "confidence",
        "alternative_interpretations",
    ]
    selected = {name: properties[name] for name in fields}
    selected["episode_label"] = {"type": "string", "enum": WORKFLOW_STAGE_LABELS}
    return {
        "type": "object",
        "properties": selected,
        "required": fields,
        "additionalProperties": False,
    }


def _probe_response_schema(scope: str) -> dict[str, Any]:
    model_schema = VLMProbeOutput.model_json_schema()
    properties = model_schema.get("properties")
    if not isinstance(properties, dict):
        raise RuntimeError("VLM probe schema did not contain object properties")
    fields = list(properties)
    selected = {name: properties[name] for name in fields}
    selected["scope"] = {"type": "string", "enum": [scope]}
    selected["observation"] = {"type": "string", "maxLength": 320}
    for field in ("visible_transition", "inferred_user_activity"):
        selected[field] = {
            "anyOf": [
                {"type": "string", "maxLength": 320},
                {"type": "null"},
            ]
        }
    selected["visible_workspace"] = {
        "anyOf": [
            {"type": "string", "maxLength": 160},
            {"type": "null"},
        ]
    }
    selected["workflow_stage"] = {"type": "string", "enum": WORKFLOW_STAGE_LABELS}
    selected["uncertainties"] = {
        "type": "array",
        "items": {"type": "string", "maxLength": 200},
        "maxItems": 3,
    }
    return {
        "type": "object",
        "properties": selected,
        "required": fields,
        "additionalProperties": False,
    }


def _parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1]).strip()
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Local VLM did not return a JSON object")
    value = json.loads(stripped[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Local VLM response JSON was not an object")
    return value


def _normalize_common_output(text: str) -> dict[str, Any]:
    """Normalize common local-model formatting variants before strict validation."""
    value = _parse_json_object(text)
    confidence = value.get("confidence")
    if isinstance(confidence, int | float) and 1.0 < confidence <= 100.0:
        value["confidence"] = confidence / 100.0
    return value
