"""Export the trained DR policy to ONNX (small file, no PyTorch needed to run it)."""
import torch
from stable_baselines3 import PPO


class PolicyForExport(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs):
        actions, _, _ = self.policy(obs, deterministic=True)
        return torch.clamp(actions, -1.0, 1.0)        # same clipping as SB3


model = PPO.load("ppo_navbot_dr", device="cpu")
net = PolicyForExport(model.policy).eval()
dummy = torch.zeros(1, 21)                               # 16 lidar + 5 numbers

torch.onnx.export(net, dummy, "navbot_policy.onnx",
                  input_names=["obs"], output_names=["action"],
                  dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
                  opset_version=17, dynamo=False)
print("saved navbot_policy.onnx")