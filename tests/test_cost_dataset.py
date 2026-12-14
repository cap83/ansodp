import json

from ansodp.cost_dataset import collect_dataset


def test_collect_dataset_writes_task_records(tmp_path):
    out = tmp_path / "tasks.jsonl"
    summary = collect_dataset(
        out,
        root=tmp_path / "runs",
        rows_values=(1_000,),
        parts_values=(3,),
        hot_values=(0.5,),
        concentrated_values=(False,),
        strategies=("rule", "shuffle"),
        repeats=1,
        parallel=False,
    )
    assert summary["runs"] == 2
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines
    assert {line["strategy"] for line in lines} == {"rule", "shuffle"}
    assert all("task" in line and line["task"]["latency_ms"] is not None for line in lines)
    assert all(line["rows"] == 1_000 for line in lines)
