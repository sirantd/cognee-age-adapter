"""The statement seam: what a ``StatementRunner`` gets, and what it promises.

The first part needs no server. It runs the adapter over ``OfflineRunner`` and
asserts the ``Purpose`` of each statement, because both plan gates select their
statements by it. The second part asserts the promises of the interface on
PostgreSQL: the transaction, the rows, and what an observer sees.
"""

from __future__ import annotations

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

from cognee.infrastructure.databases.provenance import EdgeIdentity

from cognee_age_adapter import AGEAdapter
from cognee_age_adapter.constants import NODE_LABEL
from cognee_age_adapter.cypher import compose
from cognee_age_adapter.statements import PostgresRunner, Purpose, Statement

import conftest
from statement_runners import OfflineRunner

EDGE = ("a", "b", "knows")


# ----------------------------------------------------------------------
# The purpose of each statement, server-free
# ----------------------------------------------------------------------


def test_only_the_schema_and_the_locks_are_not_data():
    """🚨 The plan gate skips a statement that is not data. A new purpose must
    not come into this set without a reason."""
    assert {purpose for purpose in Purpose if not purpose.is_data} == {
        Purpose.SCHEMA,
        Purpose.LOCK,
    }


# {case: (the call, the rows by purpose, the purposes in the order of the statements)}
CASES = {
    "read": (lambda x: x.get_node("a"), {}, [Purpose.CYPHER]),
    "node_write": (
        lambda x: x.add_nodes([{"id": "a"}]),
        {},
        [Purpose.LOCK, Purpose.CYPHER, Purpose.CYPHER],
    ),
    "edge_write": (lambda x: x.add_edge(*EDGE), {}, [Purpose.LOCK, Purpose.CYPHER]),
    "absent_edge": (lambda x: x.has_edge(*EDGE), {}, [Purpose.EDGE_IDS]),
    "edge_by_identity": (
        lambda x: x.get_edge_delete_data([EdgeIdentity(*EDGE)]),
        {Purpose.EDGE_IDS: [(1, "42")]},
        [Purpose.EDGE_IDS, Purpose.CYPHER],
    ),
    "count_relations": (lambda x: x.count_relations(["a"], 2), {}, [Purpose.COUNT_RELATIONS]),
    "edges_between": (
        lambda x: x.get_edges_between(["a"], ["b"]),
        {Purpose.EDGES_BETWEEN: [("42",)]},
        [Purpose.EDGES_BETWEEN, Purpose.CYPHER],
    ),
    "edge_texts": (
        lambda x: x.find_edge_texts_in_use(["t"]),
        {Purpose.EDGE_TEXTS_PROBE: [(True, 1)]},
        [Purpose.EDGE_TEXTS_PROBE, Purpose.EDGE_TEXTS],
    ),
    "edge_texts_not_utf8": (
        lambda x: x.find_edge_texts_in_use(["t"]),
        {Purpose.EDGE_TEXTS_PROBE: [(False, 1)]},
        [Purpose.EDGE_TEXTS_PROBE, Purpose.EDGE_TEXTS_ALL],
    ),
}


@pytest.fixture
def offline():
    return AGEAdapter(host="unused", make_statement_runner=OfflineRunner)


@pytest.mark.parametrize("case", sorted(CASES))
async def test_each_statement_has_its_purpose(offline, case):
    call, rows, purposes = CASES[case]
    offline.statement_runner.rows = rows
    await call(offline)
    assert [statement.purpose for statement in offline.statement_runner.sent] == purposes


async def test_initialize_sends_only_schema_statements(offline):
    await offline.initialize()
    assert {statement.purpose for statement in offline.statement_runner.sent} == {Purpose.SCHEMA}


def test_the_cases_cover_every_purpose():
    covered = {purpose for _, _, purposes in CASES.values() for purpose in purposes}
    assert covered | {Purpose.SCHEMA} == set(Purpose)


async def test_the_rows_of_the_runner_reach_the_caller(offline):
    offline.statement_runner.rows = {Purpose.COUNT_RELATIONS: [("a", 5)]}
    assert await offline.count_relations(["a", "b"], 3) == {"a": 3, "b": 0}


# ----------------------------------------------------------------------
# The construction, server-free
# ----------------------------------------------------------------------


def test_the_adapter_makes_its_runner_from_the_connection_settings():
    made = []

    def make(conninfo, pool_name):
        made.append((conninfo_to_dict(conninfo), pool_name))
        return OfflineRunner(conninfo, pool_name)

    adapter = AGEAdapter(host="h", database_name="graph_x", make_statement_runner=make)

    [(settings, pool_name)] = made
    assert (settings["host"], settings["dbname"]) == ("h", "graph_x")
    assert pool_name == "cognee-age-graph_x"
    assert adapter.statement_runner.sent == [], "the constructor sends nothing"


def test_the_production_runner_is_the_default():
    assert isinstance(AGEAdapter(host="unused").statement_runner, PostgresRunner)


# ----------------------------------------------------------------------
# The promises of the interface, on PostgreSQL
# ----------------------------------------------------------------------


def _create_node(adapter) -> Statement:
    text = compose(adapter._graph_name, f"CREATE (:{NODE_LABEL} {{id: 'x'}})")
    return Statement(Purpose.CYPHER, text, ("{}",))


def _committed_nodes(adapter) -> int:
    """The nodes that another connection sees."""
    with conftest.connect() as conn:
        query = f'SELECT count(*) FROM "{adapter._graph_name}"."{NODE_LABEL}"'
        return conn.execute(query).fetchone()[0]


@pytest.mark.integration
async def test_a_transaction_commits_when_its_block_ends(adapter):
    async with adapter.statement_runner.transaction() as run:
        await run(_create_node(adapter))
        assert _committed_nodes(adapter) == 0
    assert _committed_nodes(adapter) == 1


@pytest.mark.integration
async def test_a_transaction_rolls_back_when_its_block_raises(adapter):
    with pytest.raises(RuntimeError, match="stop"):
        async with adapter.statement_runner.transaction() as run:
            await run(_create_node(adapter))
            raise RuntimeError("stop")
    assert _committed_nodes(adapter) == 0


@pytest.mark.integration
async def test_run_commits_its_one_statement_and_returns_its_rows(adapter):
    runner = adapter.statement_runner
    assert await runner.run(_create_node(adapter)) == []
    assert _committed_nodes(adapter) == 1

    echo = Statement(Purpose.SCHEMA, "SELECT * FROM unnest(%s::int[])", ([1, 2],))
    assert await runner.run(echo) == [(1,), (2,)]
    no_result = Statement(Purpose.SCHEMA, "DO $$ BEGIN END $$")
    assert await runner.run(no_result) == []


@pytest.mark.integration
async def test_an_observer_can_hold_a_statement_inside_its_transaction(adapter):
    seen = []

    async def hold(statement, send):
        rows = await send(statement)
        seen.append((statement.purpose, _committed_nodes(adapter)))
        return rows

    with conftest.observed_by(adapter, hold):
        await adapter.add_nodes([{"id": "a"}])

    # The write is complete, and no other connection sees it before the commit.
    assert seen == [(Purpose.LOCK, 0), (Purpose.CYPHER, 0), (Purpose.CYPHER, 0)]
    assert _committed_nodes(adapter) == 1


@pytest.mark.integration
async def test_a_recording_has_a_failed_statement_and_ends_with_its_block(adapter):
    failing = Statement(Purpose.SCHEMA, "SELECT 1 / 0")
    with conftest.recorded(adapter) as sent:
        with pytest.raises(psycopg.errors.DivisionByZero):
            await adapter.statement_runner.run(failing)
    assert sent == [failing]

    assert await adapter.is_empty() is True
    assert sent == [failing], "the recording ended with its block"
