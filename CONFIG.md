<!-- SPDX-License-Identifier: CC-BY-SA-4.0 -->

# Configuration reference

This guide covers the options accepted by the YAML files used with
`tool-data-gen`. [config.yaml](config.yaml) is the default Toucan example.
Validate a configuration before running it:

```bash
uv run tool-data-gen validate --config config.yaml
```

The application fills omitted values from its defaults. Use only the options
documented below; unknown keys are not guaranteed to have any effect.
Authentication tokens are rejected in YAML. Authenticate with `hf auth login`
or use the `HF_TOKEN` environment variable.

## `source`

Choose a source with `source.type`, then put its options under the matching
`source.<type>` key.

### Toucan

```yaml
source:
  type: toucan
  toucan:
    dataset_id: Agent-Ark/Toucan-1.5M
    size: 100
    access_mode: full
    subset_name: multi-turn
```

| Option | Default | Description |
| --- | --- | --- |
| `dataset_id` | `Agent-Ark/Toucan-1.5M` | Hugging Face dataset repository ID. |
| `dataset_revision` | `null` | Optional immutable Hub revision for reproducible loading. |
| `dataset_name` | `Qwen3` | Dataset configuration passed to `datasets.load_dataset`. |
| `size` | `2` | Maximum source conversations to load; use `null` for no limit. Streaming and viewer modes require a finite size. |
| `access_mode` | `full` | `full`, `streaming`, or `viewer`. Streaming materializes only the requested matching rows; viewer fetches bounded rows from the Hugging Face Dataset Viewer. |
| `viewer_offset` | `0` | Starting row offset when `access_mode` is `viewer`. |
| `viewer_page_size` | `20` | Number of rows requested per viewer page. |
| `viewer_max_rows` | `100` | Maximum rows fetched through the viewer. |
| `subset_name` | `multi-turn` | Toucan subset to keep, such as `multi-turn` or `single-turn-original`. |
| `toolcall_mode` | `multi` | `single` emits one tool call per row; `multi` groups consecutive calls into one row. |
| `overall_score_threshold` | `4.5` | Minimum Toucan overall quality score. |
| `desired_tools_used_percentage` | `1.0` | Required value from Toucan's assessment; `1.0` means 100%. |
| `order_correctness_required` | `true` | Required order-correctness flag from the assessment. |
| `use_disk_cache` | `true` | Use the Hugging Face `datasets` on-disk cache. |

### ToolACE

To use ToolACE, select `toolace` and set its options:

```yaml
source:
  type: toolace
  toolace:
    size: 10
    use_disk_cache: true
```

| Option | Default | Description |
| --- | --- | --- |
| `size` | `null` | Maximum raw conversations loaded before sanitization. Malformed rows can be dropped, so the resulting row count may be smaller. |
| `use_disk_cache` | `true` | Use the preprocessing cache. |

### Existing canonical or DPO dataset

```yaml
source:
  type: existing_dpo
  existing_dpo:
    dataset_id: owner/dataset
    config: null
    split: train
    size: 100
```

| Option | Default | Description |
| --- | --- | --- |
| `dataset_id` | Required | Hugging Face dataset repository ID or local dataset path. |
| `config` | `null` | Optional dataset configuration name. |
| `split` | `train` | Dataset split to load. |
| `size` | `null` | Maximum rows to load; `null` loads the full split. Canonical and TOUMAII DPO export formats are supported. |

## `generation`

| Option | Default | Description |
| --- | --- | --- |
| `model_id` | Required | Hugging Face model ID or local model path. |
| `backend` | `auto` | `auto`, `transformers`, `vllm`, or `vllm-parallel`. `auto` selects vLLM when installed and Transformers otherwise. With automatic vLLM selection, `VLLM_NUM_GPUS` opts into the parallel backend. |
| `use_chat_template` | `true` | Use the model tokenizer's chat template. |
| `use_disk_cache` | `true` | Cache dataset preprocessing. |
| `model_ctx` | `16384` | Maximum model context length. |
| `gpu_memory_utilization` | `0.8` | vLLM GPU-memory fraction; ignored by Transformers. |
| `temperature` | `0.0` | Sampling temperature; zero is greedy decoding. |
| `max_tokens` | `512` | Maximum generated tokens; must be a positive integer. |
| `annotate` | `true` | Run registered reward annotators and store their scores in metadata. |
| `backend_kwargs` | `{}` | Optional mapping of backend-specific options, described below. |

### `generation.backend_kwargs`

The options here are passed through to the selected backend. Put
`temperature`, `max_tokens`, `gpu_memory_utilization`, and `model_ctx` at the
top level instead; they are reserved and cannot be set in `backend_kwargs`.

- **Transformers:** `device_map`, `torch_dtype`, `model_kwargs`,
  `tokenizer_kwargs`, `top_p`, `batch_size`, and `gen_kwargs`.
- **vLLM:** `turbo_mode` as the string `"True"` or `"False"`.
- **vLLM parallel:** `num_gpus`, `tensor_parallel_size`, `turbo_mode`,
  `dtype`, `quantization`, `trust_remote_code`, `revision`, `tokenizer`,
  `tokenizer_mode`, `seed`, `disable_custom_all_reduce`, `download_dir`,
  `swap_space`, `cpu_offload_gb`, `max_model_len`, `enforce_eager`,
  `max_num_seqs`, `max_num_batched_tokens`, and `enable_chunked_prefill`.
  Sampling options include `top_p`, `top_k`, `min_p`, `repetition_penalty`,
  `presence_penalty`, `frequency_penalty`, `stop`, and `stop_token_ids`.

Backend options vary by backend and installed version; unsupported options may
be ignored. When `backend` is explicitly `vllm-parallel`, `num_gpus` can be set
in `backend_kwargs`. In `auto` mode, use the `VLLM_NUM_GPUS` environment
variable instead.

## `output`

| Option | Default | Description |
| --- | --- | --- |
| `root_dir` | `outputs` | Parent directory for timestamped run output directories. |
| `write_jsonl` | `true` | Also write JSONL files alongside Parquet. |
| `write_csv_preview` | `true` | Also write a 100-row CSV preview. |

Parquet exports and a `manifest.json` are always written.

## `hub`

Hub upload is a separate command from generation and is private-only.

| Option | Default | Description |
| --- | --- | --- |
| `repo_id` | `null` | Optional `<owner>/<dataset>` target; required when uploading. |
| `private` | `true` | Must remain `true`; public uploads are refused. |
| `split` | `train` | Split name used for each uploaded export. |
| `canonical_config` | `canonical` | Hub config name for the canonical export. |
| `dpo_config` | `dpo` | Hub config name for the DPO export. |
| `sft_config` | `sft` | Hub config name for the SFT export. |
