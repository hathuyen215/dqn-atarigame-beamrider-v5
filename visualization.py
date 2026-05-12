import matplotlib.pyplot as plt
import numpy as np
import re

with open("train_logs.txt", "r", encoding="utf-8") as f:
    lines = f.readlines()

episodes, steps, rewards, bests = [], [], [], []

for line in lines:
    m = re.search(r"Episode\s+(\d+)\s+\|\s+Steps:\s+(\d+)\s+\|\s+Reward TB:\s+([\d.]+)\s+\|\s+Best:\s+([\d.]+)", line)
    if m:
        episodes.append(int(m.group(1)))
        steps.append(int(m.group(2)))
        rewards.append(float(m.group(3)))
        bests.append(float(m.group(4)))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

ax1.plot(episodes, rewards, color="steelblue", linewidth=1.5, label="Reward TB (5 ep)")
ax1.fill_between(episodes, rewards, alpha=0.2, color="steelblue")
ax1.set_xlabel("Episode")
ax1.set_ylabel("Reward TB")
ax1.set_title("Reward Trung Bình Theo Episode")
ax1.legend()
ax1.grid(alpha=0.3)

ax2.plot(steps, bests, color="orange", linewidth=1.5, label="Best Reward")
ax2.set_xlabel("Steps")
ax2.set_ylabel("Best Reward")
ax2.set_title("Kỷ Lục Reward Theo Steps")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("training_curve.png", dpi=150)
plt.show()