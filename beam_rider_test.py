import gymnasium as gym
import ale_py
import torch
import torch.nn as nn
import numpy as np

gym.register_envs(ale_py)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_env_render():
    env = gym.make("ALE/BeamRider-v5", render_mode="human")
    env = gym.wrappers.ResizeObservation(env, (84, 84))
    env = gym.wrappers.GrayscaleObservation(env)
    env = gym.wrappers.FrameStackObservation(env, 4)
    return env

class DQN(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )

    def forward(self, x):
        x = x / 255.0
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# ---- Load model ----
n_actions = 9
model = DQN(n_actions).to(device)
model.load_state_dict(torch.load("beamrider_dqn_final.pth", map_location=device))
model.eval()
print("Đã load model!")

# ---- Test ----
env = make_env_render()
n_test = 5

for episode in range(n_test):
    state, _ = env.reset()
    done = False
    total_reward = 0
    steps = 0

    while not done:
        with torch.no_grad():
            obs = torch.FloatTensor(np.array(state)).unsqueeze(0).to(device)
            action = model(obs).argmax().item()
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward
        steps += 1

    print(f"Episode {episode+1} | Steps: {steps:4d} | Reward: {total_reward:.0f}")

env.close()