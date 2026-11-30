"""``CanonicalDataset.to_df`` matches the row-by-row reference for every
``messages`` storage variant (string, ``Json()``, inferred list-of-struct)."""

import json

import pandas as pd
import pytest
from datasets import Dataset, Features, Json, Value

from tool_calling_data_generation.data_generators.models.canonical_format import (
    CanonicalDataset,
    _parse_json_column,
)

HISTORY = [
    {"role": "user", "content": "Add these."},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": "add", "arguments": {"values": [1.5, 2.25]}}}
        ],
    },
]
BASE = {
    "conv_id": ["c1"],
    "turn_id": ["1"],
    "tool_catalog": [json.dumps([{"name": "add"}])],
    "chosen_response": [json.dumps([{"role": "assistant", "content": "3.75"}])],
    "rejected_response": [json.dumps([{"role": "assistant", "content": "4"}])],
    "metadata": [json.dumps({"source": "test"})],
}


def _variants():
    string_features = Features({k: Value("string") for k in BASE})
    return {
        "string": Dataset.from_dict({**BASE, "messages": [json.dumps(HISTORY)]}),
        "json": Dataset.from_dict(
            {**BASE, "messages": [HISTORY]},
            features=Features({**string_features, "messages": Json()}),
        ),
        "list_of_struct": Dataset.from_list(
            [{**{k: v[0] for k, v in BASE.items()}, "messages": HISTORY}]
        ),
    }


def _reference(ds: Dataset, decode_messages: bool) -> pd.DataFrame:
    """The previous row-by-row implementation."""
    json_cols = {"tool_catalog", "chosen_response", "rejected_response", "metadata"}
    if decode_messages:
        json_cols.add("messages")
    rows = []
    for row in ds:
        rows.append(
            {
                col: _parse_json_column(row[col], default=row[col]) if col in json_cols else row[col]
                for col in ds.column_names
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("variant", ["string", "json", "list_of_struct"])
@pytest.mark.parametrize("decode_messages", [True, False])
def test_to_df_matches_row_by_row_reference(variant, decode_messages):
    ds = _variants()[variant]
    got = CanonicalDataset.from_hf_dataset(ds).to_df(decode_messages=decode_messages)
    want = _reference(ds, decode_messages)

    assert list(got.columns) == list(want.columns)
    assert (got.dtypes == want.dtypes).all()
    for col in want.columns:
        assert got[col].tolist() == want[col].tolist(), col
    if decode_messages and variant == "string":  # struct inference adds null keys
        assert got.iloc[0]["messages"] == HISTORY
        assert isinstance(got.iloc[0]["messages"], list)


def test_to_df_of_empty_dataset_has_no_columns():
    empty = Dataset.from_dict({**{k: [] for k in BASE}, "messages": []})
    assert CanonicalDataset.from_hf_dataset(empty).to_df().empty
    assert list(CanonicalDataset.from_hf_dataset(empty).to_df().columns) == []
