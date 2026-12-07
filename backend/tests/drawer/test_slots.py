import pytest

from drew.drawer.slots import ModelSlots, slots_state
from drew.shared.state_machine import TransitionError


class TestModelSlotsTake:
    def test_takes_slots_up_to_the_limit(self):
        slots = ModelSlots(2)
        taken = [slots.take() for _ in range(3)]

        assert taken == [True, True, False]
        assert slots.running == 2


class TestModelSlotsRelease:
    def test_frees_a_slot_for_the_next_drawing(self):
        slots = ModelSlots(1)
        slots.take()
        slots.release()

        assert slots.running == 0
        assert slots.take()

    def test_refuses_to_give_back_a_slot_nobody_took(self):
        slots = ModelSlots(1)

        with pytest.raises(TransitionError):
            slots.release()


class TestSlotsState:
    @pytest.mark.parametrize("running, expected", [(0, "idle"), (1, "busy"), (2, "full"), (3, "full")])
    def test_is_full_at_the_limit(self, running, expected):
        assert slots_state(running, 2) == expected
