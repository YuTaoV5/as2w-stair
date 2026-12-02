"""Export the strict HIM policy to a single-file ONNX for the MuJoCo side.

The estimator is command-blind (deviation d6): the mask is applied INSIDE the
graph, so the exported file already zeroes the command channels of every history
frame before the encoder.  The deployment side therefore needs no extra step.

Package lesson D1: single-file only (no dynamo external data), assert >100 kB.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

import contract as C
from cmdblind import CmdBlindHIMActorCritic

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()

dev = "cuda:0" if torch.cuda.is_available() else "cpu"
pol = CmdBlindHIMActorCritic(C.OBS_DIM, C.PRIV_DIM, C.FRAME, C.NUM_ACTIONS,
                             actor_hidden_dims=list(C.PPO["actor_hidden"]),
                             critic_hidden_dims=list(C.PPO["critic_hidden"]),
                             activation="elu", init_noise_std=C.PPO["init_noise_std"])
sd = torch.load(args.ckpt, map_location=dev, weights_only=False)
missing, unexpected = pol.load_state_dict(sd["model_state_dict"], strict=False)
assert not missing, f"missing keys: {missing}"
pol.to(dev).eval()

mask = C.encoder_mask(dev)


train_config_path = args.ckpt.parent / "train_config.json"
train_config = json.loads(train_config_path.read_text()) if train_config_path.is_file() else {}
wheel_feedback = train_config.get("wheel_velocity_observation") == "signed measured joint velocity"
max_wheel_speed = train_config.get("max_wheel_surface_speed_mps", 0.0)
wheel_limit = max_wheel_speed / (C.WHEEL_RADIUS_M * C.VEL_SCALE)
leg_alpha = train_config.get("leg_action_alpha", 1.0)


class Export(torch.nn.Module):
    """obs(1,342) -> action(1,16).  Mirrors the training act_inference path."""

    def __init__(self, pol, mask, wheel_limit, leg_alpha):
        super().__init__()
        self.pol = pol
        self.wheel_limit = wheel_limit
        self.leg_alpha = leg_alpha
        self.register_buffer("mask", mask.view(1, -1))

    def forward(self, obs):
        m = self.mask
        vel, latent = self.pol.estimator(obs * m)
        frame = obs[:, :C.FRAME]
        a = self.pol.actor(torch.cat((frame, vel, latent), dim=-1))
        if self.leg_alpha < 1.0:
            previous_legs = obs[:, 41:53]
            legs = self.leg_alpha * a[:, :12].clamp(-C.CLIP_ACTIONS, C.CLIP_ACTIONS)
            legs = legs + (1-self.leg_alpha) * previous_legs
            a = torch.cat((legs, a[:, 12:]), dim=-1)
        if self.wheel_limit > 0:
            wheel_actions = a[:, 12:].clamp(-self.wheel_limit, self.wheel_limit)
            a = torch.cat((a[:, :12], wheel_actions), dim=-1)
        return a


net = Export(pol, mask, wheel_limit, leg_alpha).to(dev)
dummy = torch.zeros(1, C.OBS_DIM, device=dev)

args.out.mkdir(parents=True, exist_ok=True)
onnx_path = args.out / "policy.onnx"

torch.onnx.export(
    net, dummy, str(onnx_path),
    input_names=["obs"], output_names=["action"],
    dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
    opset_version=17, do_constant_folding=True, dynamo=False,
)

size = onnx_path.stat().st_size
assert size > 100_000, f"ONNX too small ({size} B) -- external data?"
assert not (args.out / "policy.onnx.data").exists(), "external data file present"

meta = {
    "ckpt": str(args.ckpt),
    "wheel_velocity_observation": "signed measured joint velocity" if wheel_feedback else "zero",
    "wheel_frame_indices_zero_based": [37, 38, 39, 40],
    "max_wheel_surface_speed_mps": max_wheel_speed,
    "max_wheel_action_abs": wheel_limit,
    "leg_action_alpha": leg_alpha,
    "wheel_velocity_scale": C.OBS_SCALE["dof_vel"],
    "obs_frame": C.FRAME, "history": C.HISTORY, "hist_dim": C.OBS_DIM,
    "actor_in": C.FRAME + 3 + 16, "actions": C.NUM_ACTIONS,
    "encoder_cmd_blind": True,
    "masked_channels": int((~mask.bool()).sum()),
    "onnx_bytes": size,
    "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
    "contract_deviations": C.DEVIATIONS,
}
(args.out / "export.json").write_text(json.dumps(meta, indent=2))
print(f"EXPORTED {onnx_path}  {size} B")
print(f"sha256 {meta['onnx_sha256']}")
print(f"masked {meta['masked_channels']} / {C.OBS_DIM} channels (command)")

# parity: ONNX vs torch
import numpy as np
import onnxruntime as ort

sess = ort.InferenceProvider if False else None
so = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
x = np.random.RandomState(0).randn(1, C.OBS_DIM).astype(np.float32)
y_onnx = so.run(None, {so.get_inputs()[0].name: x})[0]
with torch.no_grad():
    y_t = net(torch.from_numpy(x).to(dev)).cpu().numpy()
err = float(np.abs(y_onnx - y_t).max())
print(f"PARITY onnx-vs-torch max|diff| = {err:.3e}")
assert err < 1e-5, err
if wheel_limit > 0:
    assert np.abs(y_onnx[:, 12:]).max() <= wheel_limit + 1e-6
meta["parity_max_abs_err"] = err
(args.out / "export.json").write_text(json.dumps(meta, indent=2))
print("EXPORT_OK")
