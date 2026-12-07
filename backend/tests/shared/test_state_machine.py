import pytest

from drew.shared.state_machine import TransitionError, create_machine, targets_of

DOOR = {
    "closed": {"open": "open", "lock": "locked"},
    "open": {"close": "closed"},
    "locked": {"unlock": ["closed", "locked"]},
}


@pytest.fixture
def door():
    """A door that opens, closes, locks, and unlocks to a state the caller picks"""
    return create_machine("door", initial="closed", states=DOOR)


class TestMachine:
    @pytest.mark.parametrize(
        "state, event, pick, expected",
        [
            ("closed", "open", None, "open"),
            ("open", "close", None, "closed"),
            ("locked", "unlock", "closed", "closed"),
            ("locked", "unlock", "locked", "locked"),
        ],
    )
    def test_follows_allowed_moves(self, door, state, event, pick, expected):
        assert door.next(state, event, pick) == expected
        assert door.move(state, event, pick) == expected
        assert door.can(state, event, pick)

    @pytest.mark.parametrize(
        "state, event, pick",
        [
            ("open", "lock", None),
            ("ajar", "close", None),
            ("locked", "unlock", "open"),
            ("locked", "unlock", None),
        ],
    )
    def test_refuses_other_moves(self, door, state, event, pick):
        assert door.next(state, event, pick) is None
        assert not door.can(state, event, pick)

        with pytest.raises(TransitionError):
            door.move(state, event, pick)

    def test_names_the_machine_state_and_move_in_the_error(self, door):
        with pytest.raises(TransitionError, match='door: "lock" isn\'t allowed from "open"'):
            door.move("open", "lock")

    def test_lists_where_a_move_starts_and_leads(self, door):
        assert door.sources("close") == ["open"]
        assert door.sources("unlock") == ["locked"]
        assert door.targets("unlock") == ["closed", "locked"]
        assert door.sources("fly") == []

    def test_exposes_its_name_states_and_starting_state(self, door):
        assert (door.name, door.initial, door.states) == ("door", "closed", ["closed", "open", "locked"])


class TestTargetsOf:
    @pytest.mark.parametrize("target, expected", [("open", ["open"]), (["closed", "locked"], ["closed", "locked"])])
    def test_lists_the_states_one_move_leads_to(self, target, expected):
        assert targets_of(target) == expected


class TestCreateMachine:
    @pytest.mark.parametrize(
        "initial, states, message",
        [
            ("a", {"a": {"go": "b"}}, 'leads to unknown state "b"'),
            ("a", {"a": {"go": ["a", "c"]}}, 'leads to unknown state "c"'),
            ("z", {"a": {}}, '"z" isn\'t a valid state'),
            ("a b", {"a b": {}}, '"a b" isn\'t a valid state'),
        ],
    )
    def test_refuses_a_broken_table(self, initial, states, message):
        with pytest.raises(ValueError, match=message):
            create_machine("broken", initial=initial, states=states)
