from monitor.periodic import Periodic


def alarms(monitor, steps, can_alarm=lambda t: True):
    return [t for t in range(1, steps + 1) if monitor(None, None, can_alarm(t))[1]]


def test_alarms_every_n_steps_with_a_zero_score():
    assert alarms(Periodic(100), 350) == [100, 200, 300]
    assert Periodic(1)(None, None) == (0.0, "undiagnosed")


def test_stays_silent_when_alarms_are_not_allowed_and_keeps_its_schedule():
    assert alarms(Periodic(100), 350, lambda t: t > 150) == [200, 300]
