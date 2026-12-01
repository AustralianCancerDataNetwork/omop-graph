"""Which oaklib interfaces the adapter implements, and which methods it cannot support."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from dataclasses import dataclass

import oaklib.interfaces as oaklib_interfaces
from oaklib.interfaces import OntologyInterface


@dataclass(frozen=True)
class ClaimedInterface:
    """
    An oaklib interface the adapter implements.

    Parameters
    ----------
    name : str
        The class name of the interface.
    methods : int
        The methods the interface defines.
    unsupported : int
        How many of them the adapter does not support.
    """

    name: str
    methods: int
    unsupported: int


@dataclass(frozen=True)
class UnsupportedMethod:
    """
    A method of an oaklib interface that the adapter marks as not supported.

    Parameters
    ----------
    interface : str
        The class name of the oaklib interface that defines the method.
    method : str
        The method name.
    when : str, optional
        The arguments for which it is not supported, None when it is not supported at all.
    reason : str
        Why it is not supported.
    is_property : bool
        Whether it is a property of the interface.
    """

    interface: str
    method: str
    when: str | None
    reason: str
    is_property: bool

    @property
    def label(self) -> str:
        """``Interface.method``, with the arguments it is not supported for after it."""
        return f"{self.interface}.{self.method}" + (f"({self.when})" if self.when else "")


def oaklib_interface_classes() -> dict[str, type[OntologyInterface]]:
    """Every interface oaklib defines below ``OntologyInterface``, keyed by class name."""
    found: dict[str, type[OntologyInterface]] = {}
    for module_info in pkgutil.iter_modules(oaklib_interfaces.__path__):
        module = importlib.import_module(f"{oaklib_interfaces.__name__}.{module_info.name}")
        for name, member in vars(module).items():
            if (
                inspect.isclass(member)
                and issubclass(member, OntologyInterface)
                and member is not OntologyInterface
                and member.__module__ == module.__name__
            ):
                found[name] = member
    return dict(sorted(found.items()))


def claimed_interface_classes() -> dict[str, type[OntologyInterface]]:
    """The oaklib interfaces the adapter implements, keyed by class name."""
    from omop_graph.oaklib_interface.omop_implementation import OMOPAlchemyImplementation

    return {
        name: interface
        for name, interface in oaklib_interface_classes().items()
        if issubclass(OMOPAlchemyImplementation, interface)
    }


def unsupported_methods() -> list[UnsupportedMethod]:
    """
    The methods of the adapter that are marked with ``unsupported``, with their interface.

    The interface is the implemented one that defines the method and has the fewest bases,
    or else an interface the adapter does not implement.

    Raises
    ------
    ValueError
        If a marked method belongs to no oaklib interface.
    """
    from omop_graph.oaklib_interface.omop_implementation import OMOPAlchemyImplementation

    claimed = sorted(claimed_interface_classes().items(), key=lambda item: len(item[1].__mro__))
    others = list(oaklib_interface_classes().items())
    found = []
    for name in dir(OMOPAlchemyImplementation):
        member = inspect.getattr_static(OMOPAlchemyImplementation, name)
        function = member.fget if isinstance(member, property) else member
        marker = getattr(function, "__unsupported__", None)
        if marker is None:
            continue
        interface = next((n for n, c in (*claimed, *others) if name in vars(c)), None)
        if interface is None:
            raise ValueError(f"{name} is marked unsupported but no oaklib interface defines it.")
        found.append(
            UnsupportedMethod(
                interface, name, marker.when, marker.reason, isinstance(member, property)
            )
        )
    return sorted(found, key=lambda method: method.label)


def claimed_interfaces() -> list[ClaimedInterface]:
    """The claimed interfaces with their method counts."""
    return [
        ClaimedInterface(
            name=name,
            methods=sum(
                inspect.isfunction(member) and not attribute.startswith("__")
                for attribute, member in vars(interface).items()
            ),
            unsupported=sum(method.interface == name for method in unsupported_methods()),
        )
        for name, interface in claimed_interface_classes().items()
    ]


def unclaimed_interface_names() -> set[str]:
    """The oaklib interfaces the adapter does not implement."""
    return set(oaklib_interface_classes()) - set(claimed_interface_classes())
