# pip install gymnasium[atari] ale-py pygame

import gymnasium as gym
import ale_py
import pygame
import numpy as np
import os
from datetime import datetime

gym.register_envs(ale_py)

SCORES_FILE = "scores.txt"
N_GAMES = 3

def get_action(keys):
    left  = keys[pygame.K_a] or keys[pygame.K_LEFT]
    right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
    fire  = keys[pygame.K_SPACE]

    if left and fire:  return 8  # LEFTFIRE
    if right and fire: return 7  # RIGHTFIRE
    if left:           return 4  # LEFT
    if right:          return 3  # RIGHT
    if fire:           return 1  # FIRE
    return 0                     # NOOP

def save_scores(name, results):
    with open(SCORES_FILE, "a", encoding="utf-8") as f:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        avg = np.mean(results)
        scores_str = " | ".join([f"Ván {i+1}: {r:.0f}" for i, r in enumerate(results)])
        f.write(f"[{timestamp}] {name:<20} | {scores_str} | TB: {avg:.0f}\n")
    print(f"Đã lưu điểm vào {SCORES_FILE}!")

def show_leaderboard():
    if not os.path.exists(SCORES_FILE):
        print("Chưa có điểm nào được lưu.")
        return
    print(f"\n{'='*60}")
    print(f"{'BẢNG ĐIỂM':^60}")
    print(f"{'='*60}")
    with open(SCORES_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()
    entries = []
    for line in lines:
        try:
            parts = line.strip().split("TB: ")
            avg = float(parts[-1])
            entries.append((avg, line.strip()))
        except:
            continue
    entries.sort(reverse=True)
    for i, (avg, line) in enumerate(entries):
        print(f"#{i+1} {line}")
    print(f"{'='*60}\n")

def play():
    pygame.init()

    name = input("Nhập tên của bạn: ").strip()
    if not name:
        name = "Anonymous"

    env = gym.make("ALE/BeamRider-v5", render_mode="human")
    results = []

    print(f"\nChào {name}!")
    print(f"Điều khiển: A/← Di chuyển trái | D/→ Di chuyển phải | SPACE Bắn")
    print(f"Kết hợp: A+SPACE = Trái+Bắn | D+SPACE = Phải+Bắn | ESC Thoát ván\n")

    for game in range(N_GAMES):
        state, _ = env.reset()
        done = False
        total_reward = 0
        steps = 0
        clock = pygame.time.Clock()
        pygame.event.clear()

        print(f"Ván {game+1}/{N_GAMES} — Bắt đầu!")

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    done = True
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        done = True

            keys = pygame.key.get_pressed()
            action = get_action(keys)

            state, reward, terminated, truncated, _ = env.step(action)
            done = done or terminated or truncated
            total_reward += reward
            steps += 1

            clock.tick(30)

        results.append(total_reward)
        print(f"Ván {game+1} kết thúc | Steps: {steps} | Reward: {total_reward:.0f}")

    env.close()
    pygame.quit()

    print(f"\n{'='*40}")
    print(f"Kết quả của {name}:")
    for i, r in enumerate(results):
        print(f"  Ván {i+1}: {r:.0f}")
    print(f"  Trung bình: {np.mean(results):.0f}")
    print(f"  Cao nhất  : {np.max(results):.0f}")
    print(f"{'='*40}")

    save_scores(name, results)

    show_leaderboard()

if __name__ == "__main__":
    play()
