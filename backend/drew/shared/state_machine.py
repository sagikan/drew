import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

NAME_PATTERN = re.compile(r"^[A-Za-z_]+$")

# A move leads to one state, or to a list of them when the caller picks one
Target = str | Sequence[str]


class TransitionError(Exception):
    """Raised for a move that a state machine doesn't allow"""

    def __init__(self, machine: str, state: str, event: str):
        """Names the machine, state and move in the message"""
        super().__init__(f'{machine}: "{event}" isn\'t allowed from "{state}"')
        self.state = state
        self.event = event


@dataclass(frozen=True)
class Machine:
    """A table of moves, {state: {move: next}}; build it with create_machine, which checks it"""

    name: str
    initial: str
    table: Mapping[str, Mapping[str, Target]]

    @property
    def states(self) -> list[str]:
        """Lists the state names, in table order"""
        return list(self.table)

    def next(self, state: str, event: str, pick: str | None = None) -> str | None:
        """Returns the state a move leads to, or None when the move isn't allowed"""
        target = self.table.get(state, {}).get(event)

        if target is None or isinstance(target, str):
            return target

        return pick if pick in target else None

    def move(self, state: str, event: str, pick: str | None = None) -> str:
        """Returns the state a move leads to, raising TransitionError when the move isn't allowed"""
        target = self.next(state, event, pick)

        if target is None:
            raise TransitionError(self.name, state, event)

        return target

    def can(self, state: str, event: str, pick: str | None = None) -> bool:
        """Checks whether a move is allowed"""
        return self.next(state, event, pick) is not None

    def sources(self, event: str) -> list[str]:
        """Lists the states a move can start from"""
        return [state for state, moves in self.table.items() if event in moves]

    def targets(self, event: str) -> list[str]:
        """Lists the states a move can lead to"""
        found = [targets_of(self.table[state][event]) for state in self.sources(event)]

        return list(dict.fromkeys(state for group in found for state in group))


def targets_of(target: Target) -> list[str]:
    """Lists the states one move can lead to"""
    return [target] if isinstance(target, str) else list(target)


def create_machine(name: str, *, initial: str, states: Mapping[str, Mapping[str, Target]]) -> Machine:
    """Builds a state machine from its table, refusing unknown states and names that aren't plain letters"""
    for state in [*states, initial]:
        if not NAME_PATTERN.match(state) or state not in states:
            raise ValueError(f'{name}: "{state}" isn\'t a valid state')

    for state, moves in states.items():
        for event, target in moves.items():
            for next_state in targets_of(target):
                if next_state not in states:
                    raise ValueError(f'{name}: "{event}" from "{state}" leads to unknown state "{next_state}"')

    return Machine(name, initial, states)
