# Model review status

No third-party checkpoint is automatically downloaded in v0.1.0. The deterministic backend is
fully available. The documented Windows reference path is Ollama with `qwen3-vl:4b-instruct`, an
Apache-2.0, 4-bit model of about 3.3 GB. It is a practical hardware fit and exposes useful GUI/OCR
capabilities, but is not integrated as a trusted clinical dependency and has not been validated on
Eclipse.

Before naming a default VLM, verify repository and checkpoint existence, immutable revision, license,
weight checksum and format, custom-code requirements, network behavior, expected inputs, action
vocabulary, published evaluation, and local hardware requirements. Eclipse-specific performance is
unknown. For each run, retain the exact digest from the local model inventory. Candidate research
projects from the original brief remain references, not dependencies; their availability and
licenses have not yet been audited in this repository.
