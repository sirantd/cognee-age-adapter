"""The test adapters of the statement seam (``cognee_age_adapter/statements.py``).

``AGEAdapter(..., make_statement_runner=<class>)`` puts one of them behind the
adapter:

* ``ObservedRunner`` sends each statement to PostgreSQL and shows it to the
  observers. An observer can record a statement, or hold it inside its
  transaction. ``conftest.new_adapter`` uses this runner.
* ``OfflineRunner`` needs no server. It records each statement and gives the
  rows, or raises the errors, that the test sets.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncIterator, Awaitable, Callable, Dict, Iterator, List, Optional

from cognee_age_adapter.statements import PostgresRunner, Purpose, Rows, Run, Statement

# Called in place of the send. It must call ``send(statement)`` once and return
# the rows. The code before that call runs before the statement, and the code
# after it runs after the statement, inside the same transaction.
Observer = Callable[[Statement, Run], Awaitable[Rows]]


def cypher_parameters(statement: Statement) -> dict:
    """The parameter map of a Cypher statement; ``{}`` for any other statement."""
    return json.loads(statement.args[0]) if statement.purpose is Purpose.CYPHER else {}


class ObservedRunner:
    """The production runner, with each statement shown to the observers."""

    def __init__(self, conninfo: str, pool_name: str):
        self._inner = PostgresRunner(conninfo, pool_name)
        self._observers: List[Observer] = []

    @contextmanager
    def observed_by(self, observer: Observer) -> Iterator[None]:
        """Show ``observer`` each statement that is sent inside the block."""
        self._observers.append(observer)
        try:
            yield
        finally:
            self._observers.remove(observer)

    async def run(self, statement: Statement) -> Rows:
        return await self._observed(self._inner.run)(statement)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[Run]:
        async with self._inner.transaction() as run:
            yield self._observed(run)

    async def close(self) -> None:
        await self._inner.close()

    def _observed(self, run: Run) -> Run:
        """``run`` inside the observers. The list is read again for each statement."""

        def inside(observer: Observer, send: Run) -> Run:
            async def observed(statement: Statement) -> Rows:
                return await observer(statement, send)

            return observed

        async def send_observed(statement: Statement) -> Rows:
            send = run
            for observer in self._observers:
                send = inside(observer, send)
            return await send(statement)

        return send_observed


class OfflineRunner:
    """Records each statement and sends nothing."""

    def __init__(self, conninfo: str = "", pool_name: str = ""):
        self.sent: List[Statement] = []
        # The statements of each transaction, one that failed included.
        self.transactions: List[List[Statement]] = []
        # The rows that a statement of each purpose returns; no entry is no row.
        self.rows: Dict[Purpose, Rows] = {}
        # The errors of the next statements of each purpose. Each entry is for one
        # statement: an error fails it, and None lets it succeed. The statements
        # after the last entry succeed.
        self.errors: Dict[Purpose, List[Optional[Exception]]] = {}
        # The errors of the next commits. Each error fails one commit.
        self.commit_errors: List[Exception] = []

    async def run(self, statement: Statement) -> Rows:
        self.sent.append(statement)
        errors = self.errors.get(statement.purpose)
        error = errors.pop(0) if errors else None
        if error is not None:
            raise error
        return self.rows.get(statement.purpose, [])

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[Run]:
        sent: List[Statement] = []
        self.transactions.append(sent)

        async def run(statement: Statement) -> Rows:
            sent.append(statement)
            return await self.run(statement)

        yield run
        # The block did not raise, so this is the commit.
        if self.commit_errors:
            raise self.commit_errors.pop(0)

    async def close(self) -> None:
        pass
