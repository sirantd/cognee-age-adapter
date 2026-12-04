"""cognee's bounded-reads contract suite (cognee 1.6.12), on AGE.

``count_relations`` and ``get_edges_between`` must answer what the interface
defaults answer on the same graph; only the speed may differ. The suite is
cognee's, imported unmodified, as ``test_contract.py`` imports the provenance
suite: the star-import binds its test functions here, and the fixture below
shadows the suite's ``adapter`` fixture, so the suite runs on AGE only.
``test_contract_pin.py`` holds the census of its cases.
"""

from __future__ import annotations

import pytest

from cognee.tests.integration.infrastructure.graph.test_graph_bounded_reads_contract import *  # noqa: F401,F403

from conftest import throwaway_adapter

# Overrides the ``pytestmark`` of the star-import: these need a server.
pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

# The suite's own fixture runs ladybug, postgres and neo4j. The pin test reads this.
PROVIDERS = ["age"]


@pytest.fixture(params=PROVIDERS)
async def adapter(request):
    """Shadows the suite's fixture of the same name; yields an AGE adapter on a new graph."""
    assert request.param == "age", f"unexpected provider: {request.param}"
    async with throwaway_adapter("bounded") as instance:
        yield instance
