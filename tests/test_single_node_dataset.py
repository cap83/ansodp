import json

from ansodp.single_node_dataset import collect_single_node_dataset


def test_collect_single_node_dataset_has_single_node_features(tmp_path):
    out = tmp_path / "tasks.jsonl"
    summary = collect_single_node_dataset(
        out,
        work=tmp_path / "work",
        facts_rows_values=(1_000,),
        dim_rows_values=(200,),
        hot_values=(0.9,),
        threads_values=(1,),
        memory_values=(256,),
        parts_values=(1,),
        repeats=1,
    )
    assert summary["runs"] == 1
    assert summary["tasks"] > 0
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert all(record["nodes"] == 1 for record in records)
    assert all(record["threads"] == 1 for record in records)
    assert all(record["workers"] == 1 for record in records)
    assert all(record["memory_mb"] == 256 for record in records)
    assert all(record["parts"] == 1 for record in records)
    assert all(record["blocks"] >= 1 for record in records)
    assert all(record["task"]["state"] == "done" for record in records)
