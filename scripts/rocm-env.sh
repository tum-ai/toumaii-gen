#!/usr/bin/env bash
# Copyright (C) 2026 Moritz Pötzsch, Andrea Gentilini, Lisa Rossgoderer, Tom Osterfeld,
# Kesava Prasad Sanjivi Arul, and Swanand Ravindra Kadhe
#
# SPDX-License-Identifier: GPL-3.0-or-later

_rocm_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
_rocm_venv="${VIRTUAL_ENV:-$_rocm_repo_root/.venv}"

if [[ ! -x "$_rocm_venv/bin/python" ]]; then
  echo "rocm-env: no virtual environment at $_rocm_venv; run 'uv sync --extra vllm-rocm' first" >&2
  return 1
fi

_rocm_site="$("$_rocm_venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
_rocm_core="$_rocm_site/_rocm_sdk_core"
_rocm_libs="$_rocm_site/_rocm_sdk_libraries"

if [[ ! -d "$_rocm_core/lib" || ! -d "$_rocm_libs/lib" ]]; then
  echo "rocm-env: bundled ROCm SDK is missing from $_rocm_site; run 'uv sync --extra vllm-rocm'" >&2
  return 1
fi

_rocm_prefix="$_rocm_libs/lib:$_rocm_core/lib:$_rocm_core/lib/llvm/lib:$_rocm_core/lib/rocm_sysdeps/lib:$_rocm_core/lib/host-math/lib"
_rocm_rest=""
IFS=':' read -r -a _rocm_entries <<< "${LD_LIBRARY_PATH:-}"
for _rocm_entry in "${_rocm_entries[@]}"; do
  [[ -z "$_rocm_entry" ]] && continue
  case "$_rocm_entry" in
    /opt/rocm|/opt/rocm/*|/opt/rocm-*|/opt/rocm-*/*) continue ;;
  esac
  _rocm_rest="${_rocm_rest:+$_rocm_rest:}$_rocm_entry"
done

export LD_LIBRARY_PATH="$_rocm_prefix${_rocm_rest:+:$_rocm_rest}"
export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx942;gfx950}"
export VLLM_TARGET_DEVICE="${VLLM_TARGET_DEVICE:-rocm}"

unset _rocm_repo_root _rocm_venv _rocm_site _rocm_core _rocm_libs _rocm_prefix _rocm_rest _rocm_entries _rocm_entry
