from ..shared.state_machine import create_machine

# The model is idle with no drawing running, busy below the limit, and full at it until a drawing finishes
SLOTS = create_machine(
    "model slots",
    initial="idle",
    states={
        "idle": {"start": ["busy", "full"]},
        "busy": {"start": ["busy", "full"], "finish": ["idle", "busy"]},
        "full": {"finish": ["idle", "busy"]},
    },
)


class ModelSlots:
    """Lets at most `limit` drawings run the model at once. Used only on the event loop, so it needs no lock"""

    def __init__(self, limit: int):
        """Starts with every slot free"""
        self.limit = limit
        self.running = 0

    def take(self) -> bool:
        """Takes a slot for a drawing; returns False when every slot is in use"""
        after = slots_state(self.running + 1, self.limit)

        if not SLOTS.can(slots_state(self.running, self.limit), "start", after):
            return False

        self.running += 1

        return True

    def release(self) -> None:
        """Gives a slot back once its drawing is done; raises if none was taken"""
        SLOTS.move(slots_state(self.running, self.limit), "finish", slots_state(self.running - 1, self.limit))
        self.running -= 1


def slots_state(running: int, limit: int) -> str:
    """Returns the SLOTS state from the drawings running and the limit"""
    if running <= 0:
        return "idle"

    return "full" if running >= limit else "busy"
