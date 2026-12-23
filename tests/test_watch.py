import pytest

from silent_dive.watch import NUDGE, STILL, Hands


class Mac:
    def __init__(self):
        self.time, self.esc, self.place = 0.0, False, (0, 0)
        self.hands = Hands(lambda: self.esc, lambda: self.place, lambda: self.time)

    def press(self, at):
        self.time = at
        for self.esc in (True, True, False):  # held for two looks: still one press
            self.hands.look()


@pytest.mark.parametrize("presses, stops", [([1], False), ([1, 1.8], True), ([1, 2.5], False), ([1, 2.5, 3], True)])
def test_only_two_quick_presses_of_esc_stop(presses, stops):
    mac = Mac()
    for at in presses:
        mac.press(at)
    assert mac.hands.stopped == stops


def test_esc_held_since_before_the_task_is_no_press():
    mac = Mac()
    mac.esc = True
    mac.hands._reset()
    mac.hands.look()
    mac.esc = False
    mac.hands.look()
    mac.press(0.5)
    assert not mac.hands.stopped


def test_a_move_is_the_users_but_not_a_nudge_or_our_own():
    mac = Mac()
    mac.time = 10
    mac.place = (NUDGE - 1, 0)
    mac.hands.look()
    assert not mac.hands.busy()
    with mac.hands.ours():
        mac.place = (500, 500)
        mac.hands.look()
    mac.hands.look()
    assert not mac.hands.busy()
    mac.place = (600, 500)
    mac.hands.look()
    assert mac.hands.busy()
    mac.time += STILL + 0.01
    assert not mac.hands.busy()


def test_the_next_task_starts_afresh():
    mac = Mac()
    mac.hands.stopped = True
    with mac.hands as hands:
        assert not hands.stopped
