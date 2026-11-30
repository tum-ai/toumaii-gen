#!/usr/bin/env bash
# Copyright (C) 2026 Moritz Pötzsch, Andrea Gentilini, Lisa Rossgoderer, Tom Osterfeld,
# Kesava Prasad Sanjivi Arul, and Swanand Ravindra Kadhe
#
# SPDX-License-Identifier: GPL-3.0-or-later

set -euo pipefail

_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$_repo_root"

uv sync --extra vllm-rocm --inexact --project "$_repo_root"
source "$_repo_root/scripts/rocm-env.sh"
exec uv run --extra vllm-rocm --inexact --project "$_repo_root" "$@"
