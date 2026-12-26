"""The surface gate: the adapter covers its target surface, with signatures that match.

Deliberately needs NO AGE server. Whether every abstract method is present
is a property of the class object (``__abstractmethods__``), and signature drift
is a property of two ``inspect.Signature`` objects — turning either into an
integration test would mean the cheapest, highest-value check only runs when
infrastructure happens to be up.

The signature check is the one that earns its keep. cognee calls most of these
from inside a pipeline, so a drifted parameter surfaces as a TypeError three
layers from the cause, during a drain, at 03:00.
"""

from __future__ import annotations

import inspect

import pytest

from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface

from cognee_age_adapter import AGEAdapter

# Reached by cognee's runtime, so the adapter must implement them even though the
# interface supplies a raising default. Derived in the spec by grepping every
# call site outside the adapter implementations themselves.
RUNTIME_REACHED = frozenset(
    """
    attach_edge_source_refs attach_node_source_refs delete_edge_triples
    find_edge_source_refs_by_data find_edge_source_refs_by_dataset
    find_edge_source_refs_by_pipeline_run find_edge_texts_in_use
    find_edges_by_source_ref find_node_source_refs_by_data find_node_source_refs_by_dataset
    find_node_source_refs_by_pipeline_run find_nodes_by_source_ref
    get_edge_delete_data get_graph_metadata get_node_delete_data
    get_node_truth_state get_triplets_batch remove_edge_source_refs
    remove_node_source_refs set_graph_metadata set_node_truth_state
    update_chunk_index
    """.split()
)

# ⚠ Scoped as "override only if slow", and that was wrong. The interface's
# default is a NO-OP, while the provenance contract suite asserts the tags are
# actually removed — so a backend that inherits it fails
# `test_remove_belongs_to_set_tags_scoped_and_unscoped`. Both in-core adapters
# that pass the suite implement it. Folded into the target here so the
# correction has a test behind it: the build target is 41 methods, not 40.
MUST_OVERRIDE_A_REAL_DEFAULT = frozenset({"remove_belongs_to_set_tags"})

# Left inheriting the raising default on purpose. Asserted explicitly so that "we
# skipped these" stays a decision with a test behind it rather than an oversight
# nobody notices — which is the whole reason this set is a closed list and not a
# comment.
#
# The eight weight methods are reached by NOTHING in cognee's runtime.
#
# `update_node` (added to the interface in cognee 1.5.0) is the one entry with a
# caller: `cognee/tasks/storage/close_node.py`, the bi-temporal "stamp valid_to"
# helper. It is safe to leave raising because that caller CATCHES
# NotImplementedError, logs a warning and returns False — and because nothing on
# the cognify, recall or delete path calls close_node at all (only a docstring in
# DataPoint.py references it). Upstream declares it an "optional extension" for
# exactly this reason. 💡 If a caller ever lands on the cognify path, implement it
# as a read-modify-write MERGE and move it into RUNTIME_REACHED.
#
# ``get_node_ids_by_property`` and ``get_outgoing_edge_keys`` (cognee 1.6.11) are
# reached only by the code-graph load (``codify``). The homelab never runs it, and
# the default raises NotImplementedError, so only a code-graph load fails.
DELIBERATELY_UNIMPLEMENTED = frozenset(
    """
    get_edge_feedback_weights get_edge_frequency_weights get_node_feedback_weights
    get_node_frequency_weights set_edge_feedback_weights set_edge_frequency_weights
    set_node_feedback_weights set_node_frequency_weights
    update_node get_node_ids_by_property get_outgoing_edge_keys
    """.split()
)

# The interface has a default that gives a correct result for each of these. The
# adapter overrides it with a read that uses an edge index.
OPTIONAL_OVERRIDES = frozenset({"count_relations", "get_edges_between"})

# The adapter inherits these defaults. cognee 1.6.19 calls all of them. Each
# default gives a correct result through a read that the adapter implements, but
# it reads more than the answer needs.
INHERITED_DEFAULTS = {
    "get_top_degree_node_ids": (
        "The graph view calls it for its seed nodes. The default reads get_graph_data."
    ),
    "iter_bounded_neighborhood": (
        "The graph view calls it for its nodes and edges. The default reads get_neighborhood."
    ),
    "get_entity_type_names": (
        "The graph view calls it for the types of entities. The default reads get_neighborhood."
    ),
    "get_graph_counts": "The graph summaries call it. The default reads get_graph_metrics.",
    "get_timestamps_in_range": "The temporal retriever calls it. The default reads get_graph_data.",
    "get_temporal_anchors": "The temporal retriever calls it. The default reads get_neighborhood.",
}

# The interface of cognee 1.6.19 does not have these names, and the adapter does
# not define them. They stay in DELIBERATELY_UNIMPLEMENTED, because the
# membership of that list is fixed. The census permits these names only, and only
# in that list.
NOT_ON_THE_INTERFACE = frozenset(
    """
    get_edge_frequency_weights get_node_frequency_weights
    set_edge_frequency_weights set_node_frequency_weights
    """.split()
)

# The public methods of the adapter that the interface does not have.
ADAPTER_ONLY = frozenset(
    """
    close find_edge_source_refs_by_document find_node_source_refs_by_document
    get_id_filtered_graph_data has_node initialize serialize_properties
    """.split()
)

# A public method of the interface is abstract or is in exactly one of these.
SURFACE_LISTS = {
    "RUNTIME_REACHED": RUNTIME_REACHED,
    "MUST_OVERRIDE_A_REAL_DEFAULT": MUST_OVERRIDE_A_REAL_DEFAULT,
    "OPTIONAL_OVERRIDES": OPTIONAL_OVERRIDES,
    "INHERITED_DEFAULTS": frozenset(INHERITED_DEFAULTS),
    "DELIBERATELY_UNIMPLEMENTED": DELIBERATELY_UNIMPLEMENTED,
}


def _interface_methods() -> frozenset[str]:
    return frozenset(
        name
        for name, _ in inspect.getmembers(GraphDBInterface, inspect.isroutine)
        if not name.startswith("_")
    )


def _abstract_methods() -> frozenset[str]:
    return frozenset(
        name
        for name, value in vars(GraphDBInterface).items()
        if getattr(value, "__isabstractmethod__", False)
    )


def test_adapter_is_concrete():
    """Every abstract method is implemented."""
    assert AGEAdapter.__abstractmethods__ == frozenset(), (
        "unimplemented abstract methods: "
        f"{sorted(AGEAdapter.__abstractmethods__)}"
    )


def _overridden_methods() -> frozenset[str]:
    """The interface methods that the adapter must define with a compatible signature."""
    return (
        _abstract_methods() | RUNTIME_REACHED | MUST_OVERRIDE_A_REAL_DEFAULT | OPTIONAL_OVERRIDES
    )


def _target() -> frozenset[str]:
    return _overridden_methods() | {"has_node"}


def _defined_on_the_adapter() -> frozenset[str]:
    """The names that the adapter defines. Inherited interface names do not count."""
    own = set()
    for klass in AGEAdapter.__mro__:
        if klass is GraphDBInterface:
            break
        own |= set(vars(klass))
    return frozenset(own)


def test_each_interface_method_has_one_surface_category():
    """A new method of the interface fails here until a person gives it a category."""
    abstract = _abstract_methods()
    wrong = {}
    for name in sorted(_interface_methods()):
        categories = [label for label, names in SURFACE_LISTS.items() if name in names]
        if name in abstract:
            categories.append("abstract")
        if len(categories) != 1:
            wrong[name] = categories

    assert not wrong, f"each interface method needs exactly one category: {wrong}"


def test_each_listed_name_is_on_the_interface():
    known = _interface_methods()
    permitted = {"DELIBERATELY_UNIMPLEMENTED": NOT_ON_THE_INTERFACE}
    unknown = {
        label: sorted(extra)
        for label, names in SURFACE_LISTS.items()
        if (extra := names - known - permitted.get(label, frozenset()))
    }

    assert not unknown, f"names that the interface does not have: {unknown}"


def test_public_methods_that_are_not_on_the_interface_are_named():
    public = {
        name
        for name in _defined_on_the_adapter()
        if not name.startswith("_") and inspect.isroutine(getattr(AGEAdapter, name))
    }

    assert sorted(public - _interface_methods()) == sorted(ADAPTER_ONLY)


def test_target_surface_is_defined_on_the_adapter():
    """The whole target is defined here, not inherited from the interface."""
    missing = sorted(_target() - _defined_on_the_adapter())
    assert not missing, f"target methods still inherited from the interface: {missing}"


def test_weight_surface_is_left_inherited_on_purpose():
    """The deliberately-unimplemented methods must NOT be implemented — see the spec."""
    unexpected = sorted(DELIBERATELY_UNIMPLEMENTED & _defined_on_the_adapter())
    assert not unexpected, (
        "these are reached by nothing in cognee's runtime and were deliberately "
        f"left raising; implementing them needs a spec change first: {unexpected}"
    )


def test_inherited_defaults_are_not_overridden():
    """An override must move to a list that checks its signature."""
    overridden = sorted(INHERITED_DEFAULTS.keys() & _defined_on_the_adapter())
    assert not overridden, f"listed as inherited, but defined on the adapter: {overridden}"


@pytest.mark.parametrize("name", sorted(_overridden_methods()))
def test_signature_does_not_narrow_the_interface(name):
    """Every call valid against GraphDBInterface must be valid against us.

    Not exact equality — cognee's own adapters do not match the interface
    literally, and requiring it would be a test of a convention nobody follows.
    Measured against 1.4.1 (not re-measured against the 1.5.2 pin):
    `query(self, query, params)` on the interface becomes
    `params=None` on Neo4j, ladybug AND Postgres, and Postgres additionally
    renames the first parameter to `query_str`.

    So the rule is widening-only:
      * same parameter names, order and kinds  — positional calls keep working
      * we may ADD a default where the interface has none  — widens acceptance
      * we may NOT drop a default the interface declares  — would break callers
      * we may NOT add a new required parameter            — same

    Annotations are excluded: this module uses ``from __future__ import
    annotations``, so ours are strings and theirs are types — a formatting
    difference, not drift.
    """
    ours = list(inspect.signature(getattr(AGEAdapter, name)).parameters.values())
    theirs = list(inspect.signature(getattr(GraphDBInterface, name)).parameters.values())

    assert [p.name for p in ours] == [p.name for p in theirs], (
        f"{name}: parameter names/order drifted\n"
        f"  ours:   {[p.name for p in ours]}\n  theirs: {[p.name for p in theirs]}"
    )
    assert [p.kind for p in ours] == [p.kind for p in theirs], f"{name}: parameter kinds drifted"

    for mine, mandated in zip(ours, theirs):
        if mandated.default is not inspect.Parameter.empty:
            assert mine.default is not inspect.Parameter.empty, (
                f"{name}: parameter {mine.name!r} drops the interface's default "
                f"{mandated.default!r} — that narrows acceptance and breaks callers "
                f"who omit it"
            )
