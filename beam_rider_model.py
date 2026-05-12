import gymnasium as gym
import ale_py
import torch
import torch.nn as nn
import numpy as np
from collections import deque
import random
import os

gym.register_envs(ale_py)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_env():
    env = gym.make("ALE/BeamRider-v5")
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

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)).to(device),
            torch.LongTensor(np.array(actions)).to(device),
            torch.FloatTensor(np.array(rewards)).to(device),
            torch.FloatTensor(np.array(next_states)).to(device),
            torch.FloatTensor(np.array(dones)).to(device)
        )

    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(self, n_actions):
        self.n_actions = n_actions
        self.online_net = DQN(n_actions).to(device)
        self.target_net = DQN(n_actions).to(device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=0.0001)
        self.buffer = ReplayBuffer(capacity=100000)
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9999
        self.gamma = 0.99
        self.batch_size = 32
        self.target_update_freq = 1000
        self.steps = 0

    def select_action(self, state, env):
        if np.random.random() < self.epsilon:
            return env.action_space.sample()
        with torch.no_grad():
            obs = torch.FloatTensor(np.array(state)).unsqueeze(0).to(device)
            return self.online_net(obs).argmax().item()

    def train(self):
        if len(self.buffer) < self.batch_size:
            return
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        current_q = self.online_net(states).gather(1, actions.unsqueeze(1))
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = (rewards + self.gamma * next_q * (1 - dones)).unsqueeze(1)
        loss = nn.MSELoss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

    def save_checkpoint(self, path, total_steps):
        torch.save({
            'steps': total_steps,
            'model': self.online_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, path)
        print(f"Lưu checkpoint tại step {total_steps}")

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=device)
        self.online_net.load_state_dict(ckpt['model'])
        self.target_net.load_state_dict(ckpt['model'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.epsilon = ckpt['epsilon']
        print(f"Đã load checkpoint từ step {ckpt['steps']}")
        return ckpt['steps']

# ---- Hyperparameters ----
N_STEPS        = 5_000_000
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_FREQ = 100_000
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

env = make_env()
n_actions = env.action_space.n
agent = DQNAgent(n_actions)

start_steps = 0
latest_ckpt = f"{CHECKPOINT_DIR}/latest.pth"
if os.path.exists(latest_ckpt):
    start_steps = agent.load_checkpoint(latest_ckpt)

total_steps = start_steps
episode = 0
rewards_history = []

print(f"Bắt đầu train từ step {total_steps} → {N_STEPS}")

while total_steps < N_STEPS:
    state, _ = env.reset()
    done = False
    episode_reward = 0
    episode += 1

    while not done:
        action = agent.select_action(state, env)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        agent.buffer.push(np.array(state), action, reward, np.array(next_state), done)
        agent.train()
        state = next_state
        episode_reward += reward
        total_steps += 1

        if total_steps % CHECKPOINT_FREQ == 0:
            agent.save_checkpoint(latest_ckpt, total_steps)
            agent.save_checkpoint(f"{CHECKPOINT_DIR}/step_{total_steps}.pth", total_steps)

    rewards_history.append(episode_reward)

    if episode % 10 == 0:
        avg = np.mean(rewards_history[-10:])
        print(f"Episode {episode:4d} | Steps: {total_steps:8d} | Reward TB: {avg:7.2f} | ε: {agent.epsilon:.4f}")

torch.save(agent.online_net.state_dict(), "beamrider_dqn_final.pth")
print("Train xong - đã lưu model")
env.close()