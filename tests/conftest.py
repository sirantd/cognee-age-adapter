"""Shared fixtures: an adapter on a throwaway AGE graph.

The connection settings come from the environment, with the defaults of the
local container in the README:

* ``AGE_HOST`` and ``AGE_PORT`` name the PostgreSQL server.
* ``AGE_USER`` and ``AGE_PASSWORD`` name the graph role. 🚨 It is never a
  superuser: ``test_role.py`` fails the run if it is one.
* ``AGE_DATABASE`` names the graph database, where the extension exists.
* ``AGE_REQUIRED`` is ``1`` in CI. 🚨 A skipped gate is a green gate. Without a
  server the fixtures skip, which is right on a laptop and a false pass in CI.
  With this flag set, an unreachable server fails the run instead.
"""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager, contextmanager
from typing import ContextManager, Iterator, NoReturn

import psycopg
import pytest

from cognee_age_adapter import AGEAdapter
from cognee_age_adapter.constants import EDGE_LABEL, METADATA_LABEL, NODE_LABEL
from cognee_age_adapter.statements import Rows, Run, Statement

from statement_runners import ObservedRunner, Observer

# The label tables of a graph: the 3 labels of the adapter and the 2 base tables
# of AGE. The plan gate and the index test use this name.
LABEL_TABLES = (NODE_LABEL, EDGE_LABEL, METADATA_LABEL, "_ag_label_vertex", "_ag_label_edge")

HOST = os.getenv("AGE_HOST", "127.0.0.1")
PORT = int(os.getenv("AGE_PORT", "5432"))
USER = os.getenv("AGE_USER", "cognee_graph")
PASSWORD = os.getenv("AGE_PASSWORD", "cognee_graph")
DATABASE = os.getenv("AGE_DATABASE", "cognee_graph")
REQUIRE_SERVER = os.getenv("AGE_REQUIRED", "").strip().lower() in {"1", "true", "yes"}


def connect() -> psycopg.Connection:
    """A plain connection as the graph role, for test setup and assertions."""
    return psycopg.connect(
        host=HOST, port=PORT, user=USER, password=PASSWORD, dbname=DATABASE, autocommit=True
    )


def unreachable(exc: Exception) -> NoReturn:
    message = f"AGE not reachable at {HOST}:{PORT}/{DATABASE} as {USER}: {exc}"
    if REQUIRE_SERVER:
        pytest.fail(message)
    pytest.skip(message)


def drop_graph(name: str) -> None:
    with connect() as conn:
        try:
            conn.execute("SELECT ag_catalog.drop_graph(%s, true)", (name,))
        except psycopg.errors.InvalidSchemaName:
            pass  # the graph was never created


def index_names(graph_name: str) -> set[str]:
    """The indexes of the graph, from the catalog."""
    with connect() as conn:
        rows = conn.execute("SELECT indexname FROM pg_indexes WHERE schemaname = %s", (graph_name,))
        return {name for (name,) in rows}


def new_adapter(graph_name: str) -> AGEAdapter:
    """An adapter on the test server. Its statements can be observed (``recorded``)."""
    return AGEAdapter(
        host=HOST,
        port=PORT,
        graph_database_username=USER,
        graph_database_password=PASSWORD,
        postgres_database=DATABASE,
        graph_database_name=graph_name,
        make_statement_runner=ObservedRunner,
    )


def observed_by(adapter: AGEAdapter, observer: Observer) -> ContextManager[None]:
    """Show ``observer`` each statement that ``adapter`` sends inside the block."""
    runner = adapter.statement_runner
    assert isinstance(runner, ObservedRunner), "new_adapter makes an adapter that can be observed"
    return runner.observed_by(observer)


@contextmanager
def recorded(adapter: AGEAdapter) -> Iterator[list[Statement]]:
    """Record every statement that ``adapter`` sends inside the block.

    Each one is exactly what PostgreSQL receives. A statement that fails is in
    the list too.
    """
    sent: list[Statement] = []

    async def record(statement: Statement, send: Run) -> Rows:
        sent.append(statement)
        return await send(statement)

    with observed_by(adapter, record):
        yield sent


@asynccontextmanager
async def throwaway_adapter(prefix: str):
    """An initialized adapter on a new graph, dropped afterwards."""
    graph_name = f"{prefix}_{uuid.uuid4().hex[:12]}"
    adapter = new_adapter(graph_name)
    try:
        # 🚨 Nothing else creates the labels and the indexes. cognee calls this
        # when it builds the engine; the fixture stands in for that.
        await adapter.initialize()
    except (psycopg.OperationalError, OSError) as exc:
        await adapter.close()
        unreachable(exc)
    try:
        yield adapter
    finally:
        await adapter.close()
        drop_graph(graph_name)


@pytest.fixture
async def adapter():
    async with throwaway_adapter("test") as instance:
        yield instance
