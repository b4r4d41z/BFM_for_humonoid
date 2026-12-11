from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from isaaclab_wrapper.policy_scheduler import PolicyScheduler


def test_policy_scheduler_10hz_on_60hz_control_and_holds_cached_actions():
    scheduler = PolicyScheduler(policy_hz=10.0, control_hz=60.0)
    calls = []

    def infer():
        calls.append(len(calls))
        return torch.full((1, 26), float(len(calls)))

    actions = []
    inferred = []
    for _ in range(60):
        action, did_infer = scheduler.tick(infer)
        actions.append(action.clone())
        inferred.append(did_infer)

    assert sum(inferred) == pytest.approx(10, abs=1)
    assert len(calls) == sum(inferred)
    assert torch.equal(actions[1], actions[0])
    assert torch.equal(actions[5], actions[0])
    assert inferred[0] is True
    assert inferred[1] is False
    assert inferred[6] is True


def test_policy_scheduler_supports_non_integer_ratios_with_accumulated_time():
    scheduler = PolicyScheduler(policy_hz=7.0, control_hz=60.0)
    call_count = 0

    def infer():
        nonlocal call_count
        call_count += 1
        return torch.full((1, 26), float(call_count))

    inferred_steps = []
    for step in range(120):
        _, did_infer = scheduler.tick(infer)
        if did_infer:
            inferred_steps.append(step)

    # Around two seconds at 7 Hz, including the mandatory initial action.
    assert len(inferred_steps) == pytest.approx(14, abs=1)
    gaps = np.diff(inferred_steps)
    assert set(gaps).issubset({8, 9})
