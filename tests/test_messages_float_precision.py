# Copyright (C) 2026 Moritz Pötzsch, Andrea Gentilini, Lisa Rossgoderer, Tom Osterfeld,
# Kesava Prasad Sanjivi Arul, and Swanand Ravindra Kadhe
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Regression tests: ``messages`` is a ``json.dumps`` string column.

``messages`` used to be a HF ``Json()`` column, which serialises with pandas'
ujson (``double_precision=10``).  A history tool call
``add(a=124.49000000000001)`` was stored as ``add(a=124.49)``, while
``chosen_response`` (written with ``json.dumps``) kept the full value, so turn
t's chosen answer no longer matched the same call in turn t+1's history.
"""

import json

from datasets import Dataset, Features, Json, Value, concatenate_datasets

from tool_calling_data_generation.data_generators.helpers import (
    prepare_canonical_for_generation,
)
from tool_calling_data_generation.data_generators.loaders.existing_dpo import (
    _messages_as_json_string,
)
from tool_calling_data_generation.data_generators.loaders.toolace import (
    _canonical_features,
)
from tool_calling_data_generation.data_generators.loaders.toucan import (
    _toucan_to_canonical_batch,
)
from tool_calling_data_generation.data_generators.models.canonical_format import (
    CanonicalDataset,
)

# Rounded by ujson at 10 decimals; all four occur in published Toucan data.
FLOATS = [45.99 + 78.5, 5.583333333333333, 1.1698585600000002, 3.141592653589793]


def _fc(name, args):
    return {"name": name, "arguments": json.dumps(args)}


def _canonical_dataset(tmp_path) -> Dataset:
    """Two-turn Toucan conversation through the loader's map, features and
    a Parquet round-trip, as the published datasets are produced."""
    first = {"values": FLOATS}
    raw = [
        {"role": "user", "content": "Sum these, then add tax."},
        {"role": "assistant", "content": "", "function_call": _fc("add", first)},
        {"role": "function", "content": "134.4"},
        {
            "role": "assistant",
            "content": "",
            "function_call": _fc("multiply", {"a": 134.4, "b": 1.0825}),
        },
        {"role": "function", "content": "145.488"},
    ]
    source = Dataset.from_dict(
        {
            "uuid": ["conv-1"],
            "available_tools": ["[]"],
            "messages": [json.dumps(raw)],
            "subset_name": ["multi-turn"],
        }
    )
    ds = source.map(
        _toucan_to_canonical_batch,
        batched=True,
        remove_columns=source.column_names,
        features=_canonical_features(),
    )
    path = tmp_path / "canonical.parquet"
    ds.to_parquet(str(path))
    return Dataset.from_parquet(str(path))


def test_history_matches_previous_chosen_response_exactly(tmp_path):
    ds = _canonical_dataset(tmp_path)
    assert isinstance(ds[1]["messages"], str)

    chosen_turn0 = json.loads(ds[0]["chosen_response"])[0]
    history_turn1 = json.loads(ds[1]["messages"])
    assistant_in_history = [m for m in history_turn1 if m["role"] == "assistant"]

    assert assistant_in_history == [chosen_turn0]
    args = assistant_in_history[0]["tool_calls"][0]["function"]["arguments"]
    assert args["values"] == FLOATS


def test_dataframe_decodes_history_by_default(tmp_path):
    ds = _canonical_dataset(tmp_path)
    cd = CanonicalDataset.from_hf_dataset(ds)
    stored_history = ds[1]["messages"]

    assert cd.to_df().iloc[1]["messages"] == json.loads(stored_history)
    storage_df = cd.to_df(decode_messages=False)
    assert storage_df.iloc[1]["messages"] == stored_history
    assert storage_df.iloc[1]["chosen_response"] == json.loads(ds[1]["chosen_response"])


def _shape(messages):
    return [
        (m["role"], m.get("content"), [c["function"]["name"] for c in m.get("tool_calls") or []])
        for m in messages
    ]


def test_exports_keep_history_from_string_column(tmp_path):
    """The SFT/DPO exports must parse the string column, not drop the history.

    (Their own ``Json`` columns still round floats; only the structure is
    compared here.)
    """
    cd = CanonicalDataset.from_hf_dataset(_canonical_dataset(tmp_path))
    history_turn1 = json.loads(cd.to_hf_dataset()[1]["messages"])
    assert len(history_turn1) == 3

    for export in (cd.to_dpo_dataset(), cd.to_sft_dataset()):
        assert _shape(export[1]["prompt"]) == _shape(history_turn1)


class _LengthTokenizer:
    """Minimal tokenizer: one token per character."""

    def __call__(self, texts, **_kwargs):
        return {"length": [len(t) for t in texts]}


def test_generation_prompts_render_history_from_string_column(tmp_path):
    cd = CanonicalDataset.from_hf_dataset(_canonical_dataset(tmp_path))
    rendered = prepare_canonical_for_generation(
        cd,
        _LengthTokenizer(),
        usable_ctx=100_000,
        max_new_tokens=0,
        prompt_format="custom",
        num_proc=1,
        cache_disable=True,
    ).to_hf_dataset()

    assert "user: Sum these, then add tax." in rendered[1]["prompt"]
    assert "tool: 134.4" in rendered[1]["prompt"]


def test_old_and_new_canonical_datasets_can_be_concatenated():
    """Datasets built before the string column (``Json()`` or list-of-struct)
    must still mix with new ones, e.g. in ``batch_annotator``."""
    hist = [{"role": "user", "content": "hi"}]
    old = Dataset.from_dict({"messages": [hist]}, features=Features({"messages": Json()}))
    structs = Dataset.from_list([{"messages": hist}])
    new = Dataset.from_dict({"messages": [json.dumps(hist)]})

    merged = concatenate_datasets(
        [_messages_as_json_string(d) for d in (old, structs, new)]
    )
    assert merged.features["messages"] == Value("string")
    assert [json.loads(m) for m in merged["messages"]] == [hist] * 3
