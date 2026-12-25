"""The statement runner: the seam at which the adapter sends a statement to PostgreSQL.

``AGEAdapter`` makes each statement, and a ``StatementRunner`` sends it. No
other code of this package sends SQL. The interface is small:

* ``run(statement)`` sends one statement outside a transaction.
* ``transaction()`` opens one transaction and gives the function that sends a
  statement in it.
* ``close()`` closes the connections.

A ``Statement`` has its text, its arguments and its ``Purpose``. The purpose is
the identity of the statement, so a caller never reads the text to find out
what a statement is.

``PostgresRunner`` is the production adapter of this seam. It hides the
connection pool: the open on the first statement, the new pool after a failure
or a close, and the real cause of a failed connection. The test adapters are in
``tests/statement_runners.py``: one shows each statement to an observer, and
one needs no server.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from typing import (
    Any,
    AsyncContextManager,
    AsyncIterator,
    Awaitable,
    Callable,
    List,
    LiteralString,
    Protocol,
    Tuple,
    cast,
)

import psycopg
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from .constants import POOL_MAX_SIZE, POOL_MIN_SIZE


class Purpose(Enum):
    """The identity of a statement: what the adapter sends it for."""

    SCHEMA = "schema"  # creates the graph, a label or an index
    LOCK = "lock"  # takes the advisory locks of a write
    CYPHER = "cypher"  # runs one Cypher query
    # The plain SQL reads of the label tables.
    EDGE_IDS = "edge_ids"
    EDGE_TEXTS = "edge_texts"
    EDGE_TEXTS_PROBE = "edge_texts_probe"
    EDGE_TEXTS_ALL = "edge_texts_all"
    COUNT_RELATIONS = "count_relations"
    EDGES_BETWEEN = "edges_between"

    @property
    def is_data(self) -> bool:
        """True if the statement reads or writes nodes or edges.

        A new purpose is a data purpose until this set names it. So the plan
        gate checks a new SQL read with no change of the gate.
        """
        return self not in (Purpose.SCHEMA, Purpose.LOCK)


@dataclass(frozen=True)
class Statement:
    """One SQL statement, exactly as PostgreSQL receives it.

    ``args`` are the values that psycopg binds. The one argument of a
    ``CYPHER`` statement is the JSON text of its parameter map.
    """

    purpose: Purpose
    text: str
    args: Any = None


Rows = List[Tuple[Any, ...]]

# Sends one statement and returns its rows: ``[]`` for a statement with no result.
Run = Callable[[Statement], Awaitable[Rows]]


class StatementRunner(Protocol):
    """Sends the statements of one adapter."""

    async def run(self, statement: Statement) -> Rows:
        """Send one statement outside a transaction; its rows."""
        ...

    def transaction(self) -> AsyncContextManager[Run]:
        """One transaction; gives the function that sends a statement in it.

        The transaction commits when the block ends, and it rolls back when the
        block raises.
        """
        ...

    async def close(self) -> None:
        """Close the connections. The next statement opens new ones."""
        ...


class PostgresRunner:
    """Sends each statement to PostgreSQL, through a connection pool.

    No connection is made here. The pool opens on the first statement, inside
    cognee's event loop.
    """

    def __init__(self, conninfo: str, pool_name: str, open_timeout: float = 15.0):
        """``open_timeout`` is how long the first connection may take, in seconds."""
        self._conninfo = conninfo
        self._pool_name = pool_name
        self._open_timeout = open_timeout
        self._pool = self._new_pool()
        self._pool_lock = asyncio.Lock()
        self._pool_open = False

    async def run(self, statement: Statement) -> Rows:
        await self._open_pool()
        async with self._pool.connection() as conn:
            async with conn.cursor() as cursor:
                return await _send(cursor, statement)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[Run]:
        await self._open_pool()
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cursor:

                    async def run(statement: Statement) -> Rows:
                        return await _send(cursor, statement)

                    yield run

    async def close(self) -> None:
        async with self._pool_lock:
            await self._pool.close()
            self._pool = self._new_pool()
            self._pool_open = False

    def _new_pool(self) -> AsyncConnectionPool:
        """Make a pool that is not open yet.

        🚨 psycopg_pool cannot open a pool again after a close. Each close puts
        a new pool in its place, or every later call fails with ``PoolClosed``.
        """
        return AsyncConnectionPool(
            self._conninfo,
            min_size=POOL_MIN_SIZE,
            max_size=POOL_MAX_SIZE,
            open=False,
            kwargs={"autocommit": True},
            # The shared PostgreSQL app restarts for its own maintenance. A
            # connection from before a restart is replaced, not handed out dead.
            check=AsyncConnectionPool.check_connection,
            name=self._pool_name,
        )

    async def _open_pool(self) -> None:
        if self._pool_open:
            return
        async with self._pool_lock:
            if self._pool_open:
                return
            try:
                await self._pool.open(wait=True, timeout=self._open_timeout)
            except PoolTimeout:
                # The server can be down for a restart. The new pool lets the
                # next call try again. 🚨 Replace it before the probe below,
                # because the probe raises.
                await self._pool.close()
                self._pool = self._new_pool()
                # The pool only says "initialization incomplete". One direct
                # connection raises the real cause: a wrong host, password or
                # database, or a role without the AGE preload.
                async with await psycopg.AsyncConnection.connect(self._conninfo):
                    pass
                raise
            self._pool_open = True


async def _send(cursor: psycopg.AsyncCursor, statement: Statement) -> Rows:
    """The one place that sends SQL.

    The SQL is composed, not literal: ``compose()`` validates the graph name
    and keeps the Cypher text inside its dollar quotes, and every value is a
    bound parameter. The cast says so to the type checker.
    """
    await cursor.execute(cast(LiteralString, statement.text), statement.args)
    return await cursor.fetchall() if cursor.description else []
