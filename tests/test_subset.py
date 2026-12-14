from ansodp.subset import Step, StepKind, Subset, Task, TaskState
from ansodp.world import ColumnStats, NodeCapacity, Topology


def _topology():
    return Topology((NodeCapacity("n0"), NodeCapacity("n1"), NodeCapacity("n2")))


def test_subset_locations_and_availability():
    subset = Subset("s1", "orders", "n0", definition="hash(o_id) % 4 = 0", rows=1000, replicas=("n1",))
    assert subset.locations() == ("n0", "n1")
    assert subset.is_available_on("n0") and subset.is_available_on("n1")
    assert not subset.is_available_on("n2")
    assert subset.validate(_topology()) == []


def test_subset_validation_catches_bad_placement():
    assert Subset("s1", "orders", "n0", replicas=("n0",)).validate(_topology())
    assert any("unknown home node" in problem for problem in Subset("s1", "orders", "ghost").validate(_topology()))
    assert any("unknown replica node" in problem for problem in Subset("s1", "orders", "n0", replicas=("ghost",)).validate(_topology()))
    assert Subset("s1", "orders", "n0", rows=-1).validate()
    assert Subset("s1", "orders", "n0", replicas=("n1", "n1")).validate()


def test_subset_can_carry_column_statistics():
    subset = Subset("s1", "orders", "n0", columns=(ColumnStats("o_id", ndv=100),))
    assert subset.columns[0].ndv == 100


def test_step_kinds_and_params():
    step = Step("st1", StepKind.SHUFFLE, inputs=("a1", "b1"), params=(("key", "o_id"), ("partitions", "8")))
    assert step.param("key") == "o_id"
    assert step.param("missing", "x") == "x"
    assert step.validate({"a1", "b1"}) == []
    assert step.validate({"a1"}) != []
    assert StepKind.REPLICATE.value == "replicate"


def test_task_state_and_facts():
    task = Task("t1", "st1", "n0", inputs=("a1",), state=TaskState.PLANNED)
    assert task.is_finished is False
    done = Task("t1", "st1", "n0", inputs=("a1",), outputs=("a2",), state=TaskState.DONE, rows_in=10, rows_out=10, latency_ms=1.5)
    assert done.is_finished is True
    assert Task("t2", "st1", "n0", state=TaskState.FAILED).is_finished is True
