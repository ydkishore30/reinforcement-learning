"""HER: DQN with and without Hindsight Experience Replay on a sparse-reward bit-flipping task."""

from stable_baselines3 import DQN, HerReplayBuffer
from stable_baselines3.common.envs import BitFlippingEnv

N_BITS = 15          # 2^15 = 32,768 possible patterns -> random success is almost impossible
STEPS = 100_000


def make_env():
    return BitFlippingEnv(n_bits=N_BITS, continuous=False, max_steps=N_BITS)


def success_rate(model, games=100):
    env = make_env()
    wins = 0
    for _ in range(games):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        wins += int(info.get("is_success", False))
    return wins / games


print("Training plain DQN (no HER) ...")
plain = DQN("MultiInputPolicy", make_env(), seed=0, device="cpu")
plain.learn(total_timesteps=STEPS)

print("Training DQN + HER ...")
her = DQN(
    "MultiInputPolicy",
    make_env(),
    replay_buffer_class=HerReplayBuffer,
    replay_buffer_kwargs=dict(
        n_sampled_goal=4,
        goal_selection_strategy="future",
    ),
    target_update_interval=1000,              # NEW: refresh the frozen copy 10x more often
    learning_starts=1000,                     # NEW
    exploration_fraction=0.3,                 # NEW: explore for longer
    policy_kwargs=dict(net_arch=[256, 256]),  # NEW: a bigger brain
    seed=0,
    device="cpu",
)
her.learn(total_timesteps=STEPS)

print(f"\nSuccess rate WITHOUT HER: {success_rate(plain):.0%}")
print(f"Success rate WITH    HER: {success_rate(her):.0%}")