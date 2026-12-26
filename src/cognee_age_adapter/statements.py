"""The statement runner: the seam at which the adapter sends a statement to PostgreSQL.

``AGEAdapter`` makes each statement except the lock, and a ``StatementRunner``
sends it. No other code of this package sends SQL. The interface is small:

* ``run(statement)`` sends one statement outside a transaction.
* ``transaction()`` opens one transaction and gives the function that sends a
  statement in it.
* ``close()`` closes the connections.

A ``Statement`` has its text, its arguments and its ``Purpose``. The purpose is
the identity of the statement, so a caller never reads the text to find out
what a statement is.

Two functions hold the rules for concurrent writers. They use only the
interface above, so the rules are the same for every runner:

* ``locked_write(runner, items, lock_name, work)`` writes items under their
  advisory locks, in transactions of at most LOCK_BATCH items.
* ``retried_write(runner, work)`` runs one transaction, and runs it again if it
  lost a race. ``locked_write`` uses it for each of its transactions.

``PostgresRunner`` is the production adapter of this seam. It hides the
connection pool: the open on the first statement, the new pool after a failure
or a close, and the real cause of a failed connection. The test adapters are in
``tests/statement_runners.py``: one shows each statement to an observer, and
one needs no server.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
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
    Sequence,
    Tuple,
    TypeVar,
    cast,
)

import psycopg
from psycopg import errors
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from cognee.shared.logging_utils import get_logger

from .constants import LOCK_BATCH, POOL_MAX_SIZE, POOL_MIN_SIZE, WRITE_ATTEMPTS

logger = get_logger("AGEAdapter")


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
    """Sends the statements of one adapter.

    The errors are a part of this interface. A statement or a commit that
    PostgreSQL refuses raises the ``psycopg.Error`` class of its SQLSTATE, with
    the message of the server. ``retried_write`` reads the class and the message
    to find a write that can run again, and ``AGEAdapter.initialize`` reads them
    to find a graph that exists. So a test runner that fails a statement must
    raise the same class.
    """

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


# ----------------------------------------------------------------------
# The rules for concurrent writers
# ----------------------------------------------------------------------

_Item = TypeVar("_Item")
_Result = TypeVar("_Result")

# What one item locks, as strings: the graph, the kind and the identity.
LockName = Tuple[str, ...]

# The errors of a write that lost a race to a concurrent writer. The write is
# idempotent, so it runs again: the second time it finds what the winner made.
_RETRIED_ERRORS = (errors.UniqueViolation, errors.DeadlockDetected, errors.SerializationFailure)

# AGE 1.8.0 (src/backend/executor/cypher_set.c): a SET on a vertex or an edge
# that a concurrent transaction updated waits for that commit, and then FAILS
# with XX000 "Entity failed to be updated: 3" (TM_Updated). A native UPDATE
# would re-check the row instead. Measured with two writers on one graph.
_AGE_UPDATE_CONFLICT = "Entity failed to be updated"

# homelab#332 D4. Measured on production 2026-11-10: with 5 writers, 9 of
# 80 batches failed after WRITE_ATTEMPTS, because each retry met the next
# writer. So a node or edge write first waits for every other writer of the
# same nodes or edges: one transaction-level advisory lock for each node id or
# edge identity, in sorted order (two writers cannot wait on each other), in
# the first statement. The Cypher statements after it read the rows only
# after the other writer committed. The lock ends with the transaction.
#
# The rows come out of unnest() in array order, and the locks are taken in
# that order: a Function Scan with no other node returns its rows in order.
_LOCK_SQL = "SELECT pg_catalog.pg_advisory_xact_lock(key) FROM unnest(%s::bigint[]) AS key"


async def locked_write(
    runner: StatementRunner,
    items: Sequence[_Item],
    lock_name: Callable[[_Item], LockName],
    work: Callable[[Run, List[_Item]], Awaitable[_Result]],
) -> List[_Result]:
    """Write ``items`` under their advisory locks; the result of each transaction.

    The items go in parts of at most LOCK_BATCH, in their order. Each part is
    one transaction: it takes the lock of each item first, in sorted order, and
    then it calls ``work(run, part)``. No item means no transaction.

    ``lock_name(item)`` names what the item locks. Two writers that use one name
    wait for each other, in every process, so each writer of a node or an edge
    must give the same name for it.

    Each transaction is a ``retried_write``. So ``work`` must be idempotent, and
    it must read inside the transaction the values that it changes. If a part
    fails, the parts before it stay written.
    """

    async def write(part: List[_Item]) -> _Result:
        keys = sorted({_lock_key(lock_name(item)) for item in part})

        async def locked_work(run: Run) -> _Result:
            await run(Statement(Purpose.LOCK, _LOCK_SQL, (keys,)))
            return await work(run, part)

        return await retried_write(runner, locked_work)

    return [
        await write(list(items[start : start + LOCK_BATCH]))
        for start in range(0, len(items), LOCK_BATCH)
    ]


async def retried_write(
    runner: StatementRunner, work: Callable[[Run], Awaitable[_Result]]
) -> _Result:
    """Call ``work(run)`` in one transaction; its result.

    A transaction that lost a race to a concurrent writer runs again from its
    start, after a short wait, up to WRITE_ATTEMPTS times. So ``work`` must be
    idempotent. These errors mean a lost race: a unique violation, a deadlock, a
    serialization failure, and the update conflict of AGE. The caller gets any
    other error at once, and it gets the error of the last attempt.
    """
    attempt = 0
    while True:
        attempt += 1
        try:
            async with runner.transaction() as run:
                return await work(run)
        except psycopg.Error as exc:
            if attempt >= WRITE_ATTEMPTS or not _lost_a_race(exc):
                raise
            await _wait_before_retry(attempt, exc)


def _lost_a_race(exc: Exception) -> bool:
    """True if ``exc`` is a write that lost a race and can run again."""
    if isinstance(exc, _RETRIED_ERRORS):
        return True
    return isinstance(exc, errors.InternalError_) and str(exc).startswith(_AGE_UPDATE_CONFLICT)


async def _wait_before_retry(attempt: int, exc: Exception) -> None:
    logger.info(
        "Write lost a race (%s), attempt %d of %d", type(exc).__name__, attempt, WRITE_ATTEMPTS
    )
    await asyncio.sleep(0.02 * attempt + random.uniform(0, 0.02))


def _lock_key(name: LockName) -> int:
    """The stable 64-bit advisory lock key of ``name``.

    Not ``hash()``: Python salts it for each process, and the key must be equal
    in every writer. A collision of two keys only makes two writers wait.
    """
    text = "\x00".join(name).encode()
    return int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "big", signed=True)
