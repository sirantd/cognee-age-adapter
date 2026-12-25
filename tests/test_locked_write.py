"""The rules for concurrent writers, at their one place: ``locked_write`` and
``retried_write`` in ``statements.py``. No test here needs a server.

The first part asserts the rules through that interface, over ``OfflineRunner``.
The second part asserts that each write of the adapter uses the interface: the
locked writes send their locks through it, and the other writes take no lock and
still run again. ``test_concurrency.py`` has the effect on PostgreSQL.
"""

from __future__ import annotations

import asyncio
from uuid import UUID

import pytest
from psycopg import errors

from cognee.infrastructure.databases.provenance import EdgeIdentity, make_source_ref_key

from cognee_age_adapter import AGEAdapter
from cognee_age_adapter.constants import LOCK_BATCH, WRITE_ATTEMPTS
from cognee_age_adapter.statements import Purpose, Statement, locked_write, retried_write

from statement_runners import OfflineRunner

WRITE = Statement(Purpose.CYPHER, "a write")

# Two owner keys of one dataset.
KEY, OTHER_KEY = (make_source_ref_key(UUID(int=1), UUID(int=data)) for data in (2, 3))


@pytest.fixture
def runner():
    return OfflineRunner()


@pytest.fixture
def adapter():
    return AGEAdapter(host="unused", make_statement_runner=OfflineRunner)


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """The waits before each retry, in seconds. No test here sleeps."""
    waited = []

    async def sleep(seconds):
        waited.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    return waited


def name_of(item):
    return ("graph", "node", str(item))


async def write_items(run, part):
    """The ``work`` of these tests: one statement, and the part as its result."""
    await run(WRITE)
    return part


def purposes(runner):
    return [[statement.purpose for statement in sent] for sent in runner.transactions]


def locked_keys(runner):
    """The keys of each lock statement. It must be the first of its transaction."""
    keys = []
    for first, *others in runner.transactions:
        assert first.purpose is Purpose.LOCK
        assert Purpose.LOCK not in [statement.purpose for statement in others]
        keys.append(first.args[0])
    return keys


# ----------------------------------------------------------------------
# The locks
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "count, sizes",
    [
        (0, []),
        (1, [1]),
        (LOCK_BATCH, [LOCK_BATCH]),
        (LOCK_BATCH + 1, [LOCK_BATCH, 1]),
        (2 * LOCK_BATCH + 1, [LOCK_BATCH, LOCK_BATCH, 1]),
    ],
)
async def test_each_transaction_locks_and_writes_one_part(runner, count, sizes):
    """The advisory locks of every session share one lock table, so one
    transaction locks at most LOCK_BATCH items."""
    items = list(range(count))
    parts = await locked_write(runner, items, name_of, write_items)

    assert [len(part) for part in parts] == sizes
    assert [item for part in parts for item in part] == items, "each item once, in its order"
    assert [len(keys) for keys in locked_keys(runner)] == sizes
    assert purposes(runner) == [[Purpose.LOCK, Purpose.CYPHER]] * len(sizes)


def test_the_limits_are_the_measured_ones():
    """The README has the measurement of LOCK_BATCH."""
    assert (LOCK_BATCH, WRITE_ATTEMPTS) == (256, 5)


async def test_the_locks_are_taken_in_sorted_order(runner):
    """Two writers that lock in one order cannot wait on each other."""
    await locked_write(runner, range(100), name_of, write_items)
    await locked_write(runner, range(99, -1, -1), name_of, write_items)

    forward, backward = locked_keys(runner)
    assert forward == sorted(forward) == backward
    assert len(set(forward)) == 100


async def test_one_name_is_locked_once(runner):
    await locked_write(runner, ["a", "b", "a"], name_of, write_items)
    [keys] = locked_keys(runner)
    assert len(keys) == 2


async def test_a_lock_key_never_changes(runner):
    """Writers in other processes, and of other versions of this package, must
    lock the same key for the same name."""
    await locked_write(runner, ["a"], lambda x: ("cognee_graph", "node", x), write_items)
    assert locked_keys(runner) == [[641086151282763633]]


# ----------------------------------------------------------------------
# The retry
# ----------------------------------------------------------------------

UPDATE_CONFLICT = errors.InternalError_("Entity failed to be updated: 3")

# {case: the call, with one statement of the purpose CYPHER in its transaction}
WRITES = {
    "retried_write": lambda runner: retried_write(runner, lambda run: run(WRITE)),
    "locked_write": lambda runner: locked_write(runner, ["a"], name_of, write_items),
}


@pytest.mark.parametrize("write", WRITES)
@pytest.mark.parametrize(
    "error",
    [
        errors.UniqueViolation("x"),
        errors.DeadlockDetected("x"),
        errors.SerializationFailure("x"),
        UPDATE_CONFLICT,
    ],
    ids=lambda error: type(error).__name__,
)
async def test_a_write_that_lost_a_race_runs_again_from_its_start(runner, write, error):
    runner.errors = {Purpose.CYPHER: [error]}
    await WRITES[write](runner)

    first, second = runner.transactions
    assert first == second, "the second transaction has every statement, the lock included"
    assert first[-1] == WRITE


@pytest.mark.parametrize("write", WRITES)
@pytest.mark.parametrize(
    "error",
    [
        errors.CheckViolation("x"),
        errors.OutOfMemory("out of shared memory"),
        errors.InternalError_("another internal error"),
        RuntimeError("Entity failed to be updated: 3"),
    ],
    ids=lambda error: type(error).__name__,
)
async def test_any_other_error_reaches_the_caller_at_once(runner, waits, write, error):
    runner.errors = {Purpose.CYPHER: [error]}
    with pytest.raises(type(error)) as raised:
        await WRITES[write](runner)

    assert raised.value is error
    assert len(runner.transactions) == 1
    assert waits == []


@pytest.mark.parametrize("write", WRITES)
async def test_the_error_of_the_last_attempt_reaches_the_caller(runner, waits, write):
    lost = [errors.UniqueViolation(str(attempt)) for attempt in range(1, WRITE_ATTEMPTS + 1)]
    runner.errors = {Purpose.CYPHER: list(lost)}
    with pytest.raises(errors.UniqueViolation) as raised:
        await WRITES[write](runner)

    assert raised.value is lost[-1]
    assert len(runner.transactions) == WRITE_ATTEMPTS
    # Each wait is longer than the one before it, with a random part of 0.02 s.
    assert len(waits) == WRITE_ATTEMPTS - 1
    for attempt, wait in enumerate(waits, start=1):
        assert 0.02 * attempt <= wait <= 0.02 * (attempt + 1)


@pytest.mark.parametrize("write", WRITES)
async def test_a_commit_that_lost_a_race_runs_the_work_again(runner, write):
    runner.commit_errors = [errors.SerializationFailure("x")]
    await WRITES[write](runner)

    first, second = runner.transactions
    assert first == second, "the second transaction has every statement, the lock included"
    assert first[-1] == WRITE


@pytest.mark.parametrize("write", WRITES)
async def test_any_other_commit_error_reaches_the_caller_at_once(runner, waits, write):
    error = errors.CheckViolation("x")
    runner.commit_errors = [error]
    with pytest.raises(errors.CheckViolation) as raised:
        await WRITES[write](runner)

    assert raised.value is error
    assert len(runner.transactions) == 1
    assert waits == []


async def test_a_lock_that_fails_runs_again(runner):
    runner.errors = {Purpose.LOCK: [errors.DeadlockDetected("x")]}
    assert await locked_write(runner, ["a"], name_of, write_items) == [["a"]]
    assert purposes(runner) == [[Purpose.LOCK], [Purpose.LOCK, Purpose.CYPHER]]


async def test_only_the_part_that_lost_a_race_runs_again(runner):
    items = list(range(2 * LOCK_BATCH))
    lost = [UPDATE_CONFLICT]

    async def lose_once_in_the_second_part(run, part):
        await run(WRITE)
        if part[0] == LOCK_BATCH and lost:
            raise lost.pop()
        return part[0]

    result = await locked_write(runner, items, name_of, lose_once_in_the_second_part)

    assert result == [0, LOCK_BATCH], "one result for each part, from its last attempt"
    first, second, again = locked_keys(runner)
    assert first != second == again


async def test_a_part_that_fails_stops_the_parts_after_it(runner):
    runner.errors = {Purpose.CYPHER: [errors.CheckViolation("x")]}
    with pytest.raises(errors.CheckViolation):
        await locked_write(runner, range(LOCK_BATCH + 1), name_of, write_items)
    assert len(runner.transactions) == 1


# ----------------------------------------------------------------------
# The writes of the adapter
# ----------------------------------------------------------------------


def _edges(ids):
    return [EdgeIdentity(node_id, "hub", "in") for node_id in ids]


# {method: the call for these ids}. Each one locks one node for each id.
NODE_WRITES = {
    "add_nodes": lambda x, ids: x.add_nodes([{"id": node_id} for node_id in ids]),
    "update_chunk_index": lambda x, ids: x.update_chunk_index(dict.fromkeys(ids, 1)),
    "set_node_truth_state": lambda x, ids: x.set_node_truth_state(
        {node_id: {"truth_alignment": [1.0]} for node_id in ids}
    ),
    "attach_node_source_refs": lambda x, ids: x.attach_node_source_refs(ids, [KEY]),
    "remove_node_source_refs": lambda x, ids: x.remove_node_source_refs(ids, [KEY]),
}

# Each one locks the edge from each id to one hub.
EDGE_WRITES = {
    "add_edges": lambda x, ids: x.add_edges([(node_id, "hub", "in", {}) for node_id in ids]),
    "attach_edge_source_refs": lambda x, ids: x.attach_edge_source_refs(_edges(ids), [KEY]),
    "remove_edge_source_refs": lambda x, ids: x.remove_edge_source_refs(_edges(ids), [KEY]),
}

LOCKED_WRITES = {**NODE_WRITES, **EDGE_WRITES}

# {method: the rows by purpose}. The graph has the node "a", or its edge to the
# hub, with one owner key. So each provenance change reads it and then writes it.
_STORED_KEYS = (f'["{OTHER_KEY}"]', "[]")
_STORED_NODE = {Purpose.CYPHER: [('"a"', *_STORED_KEYS)]}
_STORED_EDGE = {
    Purpose.EDGE_IDS: [(1, "42")],
    Purpose.CYPHER: [('"a"', '"hub"', '"in"', *_STORED_KEYS)],
}
PROVENANCE_CHANGES = {
    "attach_node_source_refs": _STORED_NODE,
    "remove_node_source_refs": _STORED_NODE,
    "attach_edge_source_refs": _STORED_EDGE,
    "remove_edge_source_refs": _STORED_EDGE,
}

UNLOCKED_WRITES = {
    "delete_node": lambda x: x.delete_node("a"),
    "delete_nodes": lambda x: x.delete_nodes(["a", "b"]),
    "delete_edge_triples": lambda x: x.delete_edge_triples(_edges(["a"])),
    "remove_belongs_to_set_tags": lambda x: x.remove_belongs_to_set_tags(["tag"]),
    "set_graph_metadata": lambda x: x.set_graph_metadata({"a": "b"}),
    "delete_graph": lambda x: x.delete_graph(),
}


@pytest.mark.parametrize("method", LOCKED_WRITES)
async def test_a_locked_write_locks_a_large_batch_in_parts(adapter, method):
    ids = [f"n{index:04}" for index in range(LOCK_BATCH + 1)]
    await LOCKED_WRITES[method](adapter, ids)

    parts = locked_keys(adapter.statement_runner)
    assert [len(keys) for keys in parts] == [LOCK_BATCH, 1]
    assert all(keys == sorted(keys) for keys in parts)


@pytest.mark.parametrize("method", LOCKED_WRITES)
async def test_a_locked_write_runs_again(adapter, method):
    adapter.statement_runner.errors = {Purpose.LOCK: [errors.DeadlockDetected("x")]}
    await LOCKED_WRITES[method](adapter, ["a"])
    first, second = locked_keys(adapter.statement_runner)
    assert first == second


@pytest.mark.parametrize("method", PROVENANCE_CHANGES)
async def test_a_provenance_write_that_lost_a_race_reads_again(adapter, method):
    """The write comes from the values of the read. A write that runs again with
    the old values removes the owner key that the winner of the race stored."""
    runner = adapter.statement_runner
    runner.rows = PROVENANCE_CHANGES[method]
    runner.errors = {Purpose.CYPHER: [None, UPDATE_CONFLICT]}
    await LOCKED_WRITES[method](adapter, ["a"])

    assert len(locked_keys(runner)) == 2
    for sent in runner.transactions:
        read, write = [s.text for s in sent if s.purpose is Purpose.CYPHER]
        assert "AS run_refs" in read and "SET " not in read
        assert ".source_ref_keys = " in write


@pytest.mark.parametrize(
    "writes, key",
    [(NODE_WRITES, 641086151282763633), (EDGE_WRITES, 3110210622759078329)],
    ids=["nodes", "edges"],
)
async def test_the_writers_of_one_node_or_edge_lock_one_key(adapter, writes, key):
    """A writer with a different key does not wait for the others."""
    for write in writes.values():
        await write(adapter, ["a"])
    assert locked_keys(adapter.statement_runner) == [[key]] * len(writes)


async def test_an_edge_name_with_nul_locks_the_edge_that_is_stored(adapter):
    """NUL is not stored, so the names with and without it are one edge."""
    for name in ("cd", "c\x00d"):
        await adapter.add_edge("a", "b", name)
        await adapter.attach_edge_source_refs([EdgeIdentity("a", "b", name)], [KEY])
    assert locked_keys(adapter.statement_runner) == [[-5053698871886184378]] * 4


@pytest.mark.parametrize("method", UNLOCKED_WRITES)
async def test_the_other_writes_take_no_lock_and_run_again(adapter, method):
    adapter.statement_runner.errors = {
        purpose: [errors.UniqueViolation("x")] for purpose in (Purpose.CYPHER, Purpose.EDGE_IDS)
    }
    await UNLOCKED_WRITES[method](adapter)

    first, second = adapter.statement_runner.transactions
    assert first == second[: len(first)]
    assert Purpose.LOCK not in {statement.purpose for statement in adapter.statement_runner.sent}
