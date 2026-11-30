<!-- SPDX-License-Identifier: CC-BY-SA-4.0 -->

# Environment variables

This page lists environment variables used by the project and its setup
scripts. For pipeline settings such as the model, source dataset, and output
directory, see [CONFIG.md](CONFIG.md).

You do not need to set environment variables for a normal generation run.
Configure them only when you want the related optional behavior or need to
adapt setup to your environment. The dataset post-processing command is an
exception: it requires the three dataset-coordinate variables listed below.

Never commit real credentials. Use `hf auth login` when possible; otherwise set
`HF_TOKEN` in your shell. [.env.example](.env.example) is only a placeholder
template.

## Variables to set

### Hugging Face authentication

| Variable | Use |
| --- | --- |
| `HF_TOKEN` | Optional Hugging Face token for Hub access. `hf auth login` is preferred. |

### Model generation

| Variable | Use |
| --- | --- |
| `VLLM_NUM_GPUS` | In `backend: auto` mode, selects the data-parallel vLLM backend and the number of GPUs to use. Set an integer count. If `backend: vllm-parallel` is explicit, use `generation.backend_kwargs.num_gpus` instead. |
| `VLLM_PARALLEL_TQDM` | Controls progress bars for the parallel vLLM backend. Bars are enabled automatically on interactive terminals; set to `0`, `false`, `no`, or `off` to disable them. |
| `VLLM_PARALLEL_TQDM_NCOLS` | Requested terminal width for parallel vLLM progress bars. The value is clamped to 30–200 columns; by default the width is based on the terminal, up to 120. |
| `CUDA_VISIBLE_DEVICES` | Standard PyTorch setting to restrict which GPUs the process can see. The parallel backend then assigns visible GPUs to its worker processes. |

### ROCm and Apple Silicon setup

| Variable | Use |
| --- | --- |
| `VIRTUAL_ENV` | `scripts/rocm-env.sh` uses this virtual-environment path when set; otherwise it uses the repository's `.venv`. |
| `LD_LIBRARY_PATH` | `scripts/rocm-env.sh` prepends the bundled ROCm libraries, removes system `/opt/rocm` paths, and preserves other entries. Usually source the helper script rather than editing this variable manually. |
| `PYTORCH_ROCM_ARCH` | ROCm target architecture list. The helper defaults to `gfx942;gfx950`; override it for a different GPU architecture. |
| `VLLM_TARGET_DEVICE` | The ROCm helper defaults this to `rocm`, but preserves a value already set in the environment. |
| `VLLM_METAL_BACKEND` | Upstream `vllm-metal` option mentioned for its experimental PyTorch/MPS path (`mps`). The default MLX path used by this project does not need it. |

### Dataset post-processing

These are set in the shell before running
`tool_calling_data_generation.post_processing.post_process_rejected`.

| Variable | Required | Use |
| --- | --- | --- |
| `TOUCAN_CLEANING_SOURCE_DATASET_ID` | Yes | Source dataset ID in `<owner>/<dataset>` form. |
| `TOUCAN_CLEANING_SOURCE_REVISION` | Yes | Immutable source commit revision for reproducible processing. |
| `TOUCAN_CLEANING_DESTINATION_DATASET_ID` | Yes | Destination dataset ID in `<owner>/<dataset>` form. It must not be the same as a source dataset. |
| `TOUCAN_CLEANING_TEMP_DIR` | No | Parent directory for this run's temporary work tree. Defaults to the system temporary directory; use scratch storage if local disk is limited. |
| `TOUCAN_CLEANING_SOURCE_CACHE_DIR` | No | Reuse an existing source cache directory instead of creating one under the temporary work tree. If set, the directory must already exist. |
| `TOUCAN_CLEANING_SUBSETS` | No | Comma-separated subset names to process. Defaults to all configured jobs; names must match jobs configured in the cleaner. |
| `TOUCAN_CLEANING_RESUME_EXISTING` | No | `0` (default) or `1`. Set to `1` when selecting only some subsets so processing can resume against an existing destination. Resume mode requires Hub upload to be enabled in the cleaner's code configuration. |

For example, set the three required dataset coordinates before starting the
cleaner:

```bash
export TOUCAN_CLEANING_SOURCE_DATASET_ID="<owner>/<source-dataset>"
export TOUCAN_CLEANING_SOURCE_REVISION="<commit-sha>"
export TOUCAN_CLEANING_DESTINATION_DATASET_ID="<owner>/<destination-dataset>"
```

The cleaner also supports the optional variables in the table above. Review
its code-level safety switches before processing or uploading data.

## Variables set internally

These are implementation details, not configuration knobs:

| Variable | Behavior |
| --- | --- |
| `TOKENIZERS_PARALLELISM` | Set to `false` by the vLLM backends. |
| `VLLM_CONFIGURE_LOGGING` | Set to `0` by the vLLM backends. |
| `HF_XET_CACHE` | Set to a run-specific cache directory by the dataset cleaner. |
| `HF_XET_CHUNK_CACHE_SIZE_BYTES` | Set to `0` by the dataset cleaner to disable the optional Xet chunk cache. |
| `HF_ASSETS_CACHE` | Set to a run-specific assets-cache directory by the dataset cleaner. |
| `CUDA_VISIBLE_DEVICES` | Set inside each parallel vLLM worker to the GPU or GPU group assigned to that worker. |
