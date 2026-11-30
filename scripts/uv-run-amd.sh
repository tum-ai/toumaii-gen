#!/usr/bin/env bash
set -euo pipefail

_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$_repo_root"

uv sync --extra vllm-rocm --inexact --project "$_repo_root"
source "$_repo_root/scripts/rocm-env.sh"
exec uv run --extra vllm-rocm --inexact --project "$_repo_root" "$@"
