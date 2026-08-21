from __future__ import annotations
import numpy as np
import pytest

pytest.importorskip("mlx.core")
import mlx.core as mx
from magi2_mlx.flow_unipc import FlowUniPCMultistepScheduler


def test_flow_unipc_two_step_schedule_and_terminal_sigma():
    scheduler = FlowUniPCMultistepScheduler(); scheduler.set_timesteps(2, shift=5.0)
    assert scheduler.timesteps.tolist() == [999, 833]
    # Official linspace starts at sigma_max=.999 and has midpoint .4995,
    # which produces .83305538 after the configured shift=5 transform.
    np.testing.assert_allclose(scheduler.sigmas, [0.99979997, 0.83305538, 0.0], rtol=1e-6)
    x = mx.array(np.ones((2, 3), np.float32)); v = mx.array(np.full((2, 3), .25, np.float32))
    y = scheduler.step(v, int(scheduler.timesteps[0]), x)
    z = scheduler.step(v, int(scheduler.timesteps[1]), y); mx.eval(z)
    assert np.isfinite(np.asarray(z)).all() and scheduler.step_index == 2
