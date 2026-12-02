"""Command-blind HIM estimator (deviation d6).

The velocity encoder must not see the command, otherwise it can learn to read the
intended velocity off the command channels and overfit to it.

Implementation: mask the 3 command channels of every history frame before the
encoder.  The ACTOR still receives the full 57-dim frame (it needs the command to
track).  Shapes are unchanged, so the export contract stays 342.

IMPORTANT (found 2026-11-27 by verify_mask.py):
upstream HIMEstimator.forward() does NOT call self.encode(); it calls
self.encoder(...) directly:
    def forward(self, obs_history):
        parts = self.encoder(obs_history.detach())
So overriding encode() alone has NO effect on the inference path.  forward() and
update() must both mask explicitly.  verify_mask.py asserts the mask changes the
estimator output.
"""
import os
import sys

import torch

import contract as C

_RSL = os.environ.get(
    "HIM_RSL_PATH", "/root/gpufree-data/refs/HIMLoco-for-Go2W-ref/upstream/rsl_rl")
if _RSL not in sys.path:
    sys.path.insert(0, _RSL)

from rsl_rl.modules.him_actor_critic import HIMActorCritic
from rsl_rl.modules.him_estimator import HIMEstimator


def _mask(obs_history):
    m = torch.zeros(obs_history.shape[-1], dtype=obs_history.dtype, device=obs_history.device)
    m[:] = 1.0
    for k in range(C.HISTORY):
        m[k * C.FRAME + C.CMD_SLICE.start: k * C.FRAME + C.CMD_SLICE.stop] = 0.0
    return obs_history * m


class CmdBlindHIMEstimator(HIMEstimator):
    def encode(self, obs_history):
        return super().encode(_mask(obs_history))

    def forward(self, obs_history):
        # upstream forward() bypasses encode(), so mask here explicitly
        masked = _mask(obs_history)
        parts = self.encoder(masked.detach())
        vel = parts[..., :3]
        z = parts[..., 3:]
        z = torch.nn.functional.normalize(z, dim=-1, p=2)
        return vel.detach(), z.detach()

    def update(self, obs_history, next_critic_obs, lr=None):
        return super().update(_mask(obs_history), next_critic_obs, lr=lr)


class CmdBlindHIMActorCritic(HIMActorCritic):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.estimator = CmdBlindHIMEstimator(
            temporal_steps=self.history_size, num_one_step_obs=self.num_one_step_obs)


def check_mask():
    m = _mask(torch.ones(1, C.OBS_DIM))
    n_off = int((m == 0).sum())
    assert n_off == C.HISTORY * 3, n_off
    for k in range(C.HISTORY):
        lo = k * C.FRAME
        assert float(m[0, lo + 0:lo + 3].sum()) == 3.0, "ang_vel must stay visible"
        assert float(m[0, lo + 3:lo + 6].sum()) == 3.0, "gravity must stay visible"
        assert float(m[0, lo + 6:lo + 9].sum()) == 0.0, "command must be masked"
        assert float(m[0, lo + 9:lo + 57].sum()) == 48.0, "proprio must stay visible"
    print(f"MASK OK: {n_off} command channels masked, {C.OBS_DIM - n_off} visible")

    # the mask MUST change the estimator output.
    # Compare the masked estimator against the UNMASKED upstream implementation on
    # the SAME input (comparing est(x*m) against est(x) would be a no-op: masking
    # an already-masked input changes nothing).
    torch.manual_seed(0)
    est = CmdBlindHIMEstimator(temporal_steps=C.HISTORY, num_one_step_obs=C.FRAME)
    x = torch.randn(4, C.OBS_DIM)
    with torch.no_grad():
        v_m, z_m = est(x)                       # masked path
        parts = est.encoder(x.detach())         # upstream path (no mask)
        v_r = parts[..., :3]
        z_r = torch.nn.functional.normalize(parts[..., 3:], dim=-1, p=2)
    dv = float((v_m - v_r).abs().max())
    dz = float((z_m - z_r).abs().max())
    print(f"  estimator(masked) vs upstream-unmasked: max|dvel|={dv:.6f}  max|dlatent|={dz:.6f}")
    assert dv > 1e-6, "MASK HAS NO EFFECT -- the estimator still sees the command"
    print("  MASK HAS EFFECT: OK")
    return True


if __name__ == "__main__":
    check_mask()
