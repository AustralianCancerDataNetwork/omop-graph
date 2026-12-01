from __future__ import annotations

import inspect

import pytest

from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.oaklib_interface._compliance import oaklib_interface_classes, unsupported_methods
from omop_graph.oaklib_interface.omop_implementation import OMOPAlchemyImplementation
from omop_graph.oaklib_interface.unsupported import OMOPUnsupportedError, unsupported

ALWAYS_UNSUPPORTED = [
    method for method in unsupported_methods() if method.when is None and not method.is_property
]


def test_every_marked_method_belongs_to_an_oaklib_interface() -> None:
    interfaces = oaklib_interface_classes()

    for method in unsupported_methods():
        assert hasattr(interfaces[method.interface], method.method), method.label


@pytest.mark.parametrize("method", ALWAYS_UNSUPPORTED, ids=lambda method: method.label)
def test_unsupported_methods_raise_with_their_reason(mock_cdm_kg: KnowledgeGraph, method) -> None:
    adapter = OMOPAlchemyImplementation(kg=mock_cdm_kg)

    with pytest.raises(OMOPUnsupportedError, match=method.method) as raised:
        getattr(adapter, method.method)("x")

    assert isinstance(raised.value, NotImplementedError)
    assert method.reason in str(raised.value)


@pytest.mark.parametrize("name", ["edge_index", "entailed_edge_index"])
def test_edge_indexes_are_unsupported(mock_cdm_kg: KnowledgeGraph, name: str) -> None:
    adapter = OMOPAlchemyImplementation(kg=mock_cdm_kg)

    with pytest.raises(OMOPUnsupportedError, match=name):
        getattr(adapter, name)


def test_a_method_unsupported_only_for_some_arguments_raises_for_those(
    mock_cdm_kg: KnowledgeGraph,
) -> None:
    adapter = OMOPAlchemyImplementation(kg=mock_cdm_kg)

    with pytest.raises(OMOPUnsupportedError, match="shortest=False"):
        adapter.paths(["OMOP:1"], ["OMOP:2"], shortest=False)


@pytest.mark.parametrize("name", ["edge_index", "entailed_edge_index"])
def test_an_unsupported_property_looks_absent_to_introspection(
    mock_cdm_kg: KnowledgeGraph, name: str
) -> None:
    adapter = OMOPAlchemyImplementation(kg=mock_cdm_kg)

    assert not hasattr(adapter, name)
    assert name not in dict(inspect.getmembers(adapter))


def test_there_are_no_definitions_to_list(mock_cdm_kg: KnowledgeGraph) -> None:
    adapter = OMOPAlchemyImplementation(kg=mock_cdm_kg)

    assert list(adapter.definitions(["OMOP:1"], include_metadata=True)) == []
    assert list(adapter.definitions(["OMOP:1"], include_metadata=True, include_missing=True)) == [
        ("OMOP:1", None, {})
    ]
    assert list(adapter.definitions(["OMOP:1"], include_missing=True)) == [("OMOP:1", None)]


class _Guarded:
    @unsupported("Unbounded.", when="flag=False", applies=lambda self, flag, **_: not flag)
    def run(self, value: int, flag: bool = True) -> int:
        return value


def test_a_condition_is_checked_on_the_arguments_of_the_call_with_the_defaults_applied() -> None:
    guarded = _Guarded()

    assert guarded.run(1) == 1
    assert guarded.run(2, flag=True) == 2
    with pytest.raises(OMOPUnsupportedError, match=r"run\(flag=False\) is not supported"):
        guarded.run(3, False)
    with pytest.raises(OMOPUnsupportedError, match="Unbounded"):
        guarded.run(value=4, flag=False)


def test_a_condition_and_its_name_are_given_together() -> None:
    with pytest.raises(ValueError, match="together"):
        unsupported("Reason.", when="flag=False")
    with pytest.raises(ValueError, match="together"):
        unsupported("Reason.", applies=lambda **_: True)
