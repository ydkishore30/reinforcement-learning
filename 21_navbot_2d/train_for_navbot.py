"""Train the policy for the REAL NavBot size (robot_r = 0.22 m) with domain randomization,
test it, and export navbot_policy.onnx."""
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from navbot_real import NavBotRealEnv
from sim2real import success_rate, ROOM, REAL

STEPS = 600_000

if __name__ == "__main__":
    venv = make_vec_env(NavBotRealEnv, n_envs=8, vec_env_cls=SubprocVecEnv,
                        env_kwargs=dict(randomize=True, **ROOM))
    model = PPO("MlpPolicy", venv, device="cpu", seed=0, verbose=0)
    print(f"training for real NavBot size ({STEPS} steps) ...")
    model.learn(STEPS)
    model.save("ppo_navbot_real_size")
    venv.close()

    print(f"perfect sim     : {success_rate(model):5.1f}%")
    print(f"real-like robot : {success_rate(model, **REAL):5.1f}%")

    class Export(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.policy = policy

        def forward(self, obs):
            a, _, _ = self.policy(obs, deterministic=True)
            return torch.clamp(a, -1.0, 1.0)

    torch.onnx.export(Export(model.policy).eval(), torch.zeros(1, 21), "navbot_policy.onnx",
                      input_names=["obs"], output_names=["action"],
                      dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
                      opset_version=17, dynamo=False)
    print("saved navbot_policy.onnx (for the real NavBot size)")