"""initialize() makes the graph, its labels and its indexes once per adapter instance.

cognee's ``get_graph_engine()`` calls ``initialize()`` on every engine lookup, so
a repeated call must not reach PostgreSQL again. A second instance (a second
process) sends every create again, and each one that exists is not an error.
"""

from __future__ import annotations

import pytest

from cognee_age_adapter.statements import Purpose

import conftest

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def test_a_repeat_call_sends_nothing(adapter):
    with conftest.recorded(adapter) as sent:
        await adapter.initialize()
        await adapter.initialize()
    assert sent == []


async def test_a_second_instance_on_the_same_graph_initializes(adapter):
    second = conftest.new_adapter(adapter._graph_name)
    try:
        with conftest.recorded(second) as sent:
            await second.initialize()
    finally:
        await second.close()
    assert {statement.purpose for statement in sent} == {Purpose.SCHEMA}
    assert any("create_graph" in statement.text for statement in sent)
    assert any("CREATE UNIQUE INDEX IF NOT EXISTS" in statement.text for statement in sent)


async def test_labels_are_created_one_statement_at_a_time(adapter):
    """🚨 Measured on AGE 1.8.0: 3,000 labels created in one transaction failed
    with ``out of shared memory``. Each create is its own statement here."""
    second = conftest.new_adapter(adapter._graph_name)
    try:
        with conftest.recorded(second) as sent:
            await second.initialize()
    finally:
        await second.close()
    assert sum(s.text.count("create_vlabel") + s.text.count("create_elabel") for s in sent) == 3
    assert all(statement.text.count("create_") <= 1 for statement in sent)
