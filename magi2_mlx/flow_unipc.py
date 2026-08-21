"""MLX port of the official Preview ``FlowUniPCMultistepScheduler``.

This deliberately implements only the source-supported Preview configuration:
flow prediction, solver_order=2, bh2, and lower-order final.  The formulas and
the step-index / converted-x0 history follow
``inference/pipeline/sampler.py`` at the pinned official commit.
"""
from __future__ import annotations

import math
import numpy as np
import mlx.core as mx


class FlowUniPCMultistepScheduler:
    """Exact MLX execution counterpart for the official Preview scheduler."""
    def __init__(self, *, num_train_timesteps: int = 1000, solver_order: int = 2,
                 shift: float = 1.0, solver_type: str = "bh2",
                 lower_order_final: bool = True) -> None:
        if solver_order != 2 or solver_type != "bh2":
            raise ValueError("only official Preview solver_order=2, solver_type='bh2' is supported")
        self.num_train_timesteps, self.solver_order = num_train_timesteps, solver_order
        self.shift, self.lower_order_final = float(shift), bool(lower_order_final)
        # Matches the initial official sigma_min/sigma_max construction.
        initial = 1.0 - np.linspace(1.0, 1.0 / num_train_timesteps, num_train_timesteps)[::-1].copy()
        initial = shift * initial / (1.0 + (shift - 1.0) * initial)
        self.sigma_min, self.sigma_max = float(initial[-1]), float(initial[0])
        self.set_timesteps(1, shift=shift)

    def set_timesteps(self, num_inference_steps: int, *, shift: float | None = None) -> None:
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps must be >= 1")
        shift = self.shift if shift is None else float(shift)
        sigmas = np.linspace(self.sigma_max, self.sigma_min, num_inference_steps + 1).copy()[:-1]
        sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
        self.sigmas = np.concatenate([sigmas, np.array([0.0])]).astype(np.float32)
        # Official source converts float timesteps to int64 (truncating toward zero).
        self.timesteps = (sigmas * self.num_train_timesteps).astype(np.int64)
        self.model_outputs: list[mx.array | None] = [None] * self.solver_order
        self.lower_order_nums = 0
        self.last_sample: mx.array | None = None
        self.step_index = 0
        self.this_order = 0

    def _convert_model_output(self, velocity: mx.array, sample: mx.array) -> mx.array:
        return sample - float(self.sigmas[self.step_index]) * velocity

    @staticmethod
    def _lambda(sigma: float) -> float:
        # torch.log(0) in the official final step yields -inf, hence lambda=+inf.
        return math.inf if sigma == 0.0 else math.log(1.0 - sigma) - math.log(sigma)

    def _p_update(self, sample: mx.array, order: int) -> mx.array:
        assert self.model_outputs[-1] is not None
        m0 = self.model_outputs[-1]
        idx = self.step_index
        sigma_t, sigma_s0 = float(self.sigmas[idx + 1]), float(self.sigmas[idx])
        alpha_t, alpha_s0 = 1.0 - sigma_t, 1.0 - sigma_s0
        h = self._lambda(sigma_t) - self._lambda(sigma_s0)
        hh, h_phi_1, b_h = -h, math.expm1(-h), math.expm1(-h)  # predict_x0 + bh2
        output = sigma_t / sigma_s0 * sample - alpha_t * h_phi_1 * m0
        if order > 1:
            previous = self.model_outputs[-2]
            assert previous is not None
            lambda_si = self._lambda(float(self.sigmas[idx - 1]))
            lambda_s0 = self._lambda(sigma_s0)
            rk = (lambda_si - lambda_s0) / h
            d1 = (previous - m0) / rk
            # The official order-2 predictor uses rhos_p=[0.5].
            output = output - alpha_t * b_h * (0.5 * d1)
        return output.astype(sample.dtype)

    def _c_update(self, model_t: mx.array, last_sample: mx.array, this_sample: mx.array,
                  order: int) -> mx.array:
        # For 2-step and low-step official lower_order_final operation this is order=1.
        # Keep the order-2 form too, so the port remains source-faithful for >=3 steps.
        assert self.model_outputs[-1] is not None
        m0 = self.model_outputs[-1]
        idx = self.step_index
        sigma_t, sigma_s0 = float(self.sigmas[idx]), float(self.sigmas[idx - 1])
        alpha_t, alpha_s0 = 1.0 - sigma_t, 1.0 - sigma_s0
        h = self._lambda(sigma_t) - self._lambda(sigma_s0)
        h_phi_1, b_h = math.expm1(-h), math.expm1(-h)
        base = sigma_t / sigma_s0 * last_sample - alpha_t * h_phi_1 * m0
        if order == 1:
            correction = 0.5 * (model_t - m0)
        else:
            previous = self.model_outputs[-2]
            assert previous is not None
            lambda_si = self._lambda(float(self.sigmas[idx - 2]))
            lambda_s0 = self._lambda(sigma_s0)
            rk = (lambda_si - lambda_s0) / h
            d1 = (previous - m0) / rk
            rks = np.array([rk, 1.0], dtype=np.float64)
            # Direct 2x2 counterpart of torch.linalg.solve(R, b) in the source.
            hh = -h; hp = math.expm1(hh) / hh - 1.0
            b = np.array([hp / math.expm1(hh), (hp / hh - 0.5) * 2.0 / math.expm1(hh)])
            rho = np.linalg.solve(np.stack([np.ones_like(rks), rks]), b)
            correction = rho[0] * d1 + rho[1] * (model_t - m0)
        return (base - alpha_t * b_h * correction).astype(this_sample.dtype)

    def step(self, velocity: mx.array, timestep: int, sample: mx.array) -> mx.array:
        del timestep  # Like the official scheduler, update uses its internal step index.
        converted = self._convert_model_output(velocity, sample)
        if self.step_index > 0 and self.last_sample is not None:
            # Official step() consumes the predictor order saved by the prior step.
            sample = self._c_update(converted, self.last_sample, sample, self.this_order)
        self.model_outputs[0] = self.model_outputs[1]
        self.model_outputs[1] = converted
        this_order = min(self.solver_order, len(self.timesteps) - self.step_index) if self.lower_order_final else self.solver_order
        this_order = min(this_order, self.lower_order_nums + 1)
        self.this_order = this_order
        self.last_sample = sample
        result = self._p_update(sample, this_order)
        if self.lower_order_nums < self.solver_order:
            self.lower_order_nums += 1
        self.step_index += 1
        return result
