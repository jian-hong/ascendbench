# Security Policy

## Supported versions

| Version | Supported |
| --- | --- |
| 0.1.x | Yes |

## Reporting a vulnerability

Do not open a public GitHub issue for security problems.

1. Use GitHub's **Report a vulnerability** flow on this repository if it is enabled.
2. Otherwise email the maintainer at `112492415+jian-hong@users.noreply.github.com` with a description, impact, and reproduction that uses only public data.

Please do not attach API keys, cloud credentials, private model weights, or customer prompts.

## Scope notes

`ascendbench` is an offline-first benchmark kit. The `cpu-stub` backend and GitHub Actions CI must never require secrets. Hardware backends (`cuda-vllm`, `ascend-vllm`) load public Hugging Face model IDs only and set `trust_remote_code=False`.
