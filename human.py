import gymnasium as gym
import ale_py
import pygame
import numpy as np

gym.register_envs(ale_py)

def get_action(keys):
    left  = keys[pygame.K_a] or keys[pygame.K_LEFT]
    right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
    fire  = keys[pygame.K_SPACE]

    if left and fire:  return 8
    if right and fire: return 7
    if left:           return 4
    if right:          return 3
    if fire:           return 1
    return 0

def play():
    pygame.init()
    env = gym.make("ALE/BeamRider-v5", render_mode="human")
    n_games = 3
    results = []

    for game in range(n_games):
        state, _ = env.reset()
        done = False
        total_reward = 0
        steps = 0
        clock = pygame.time.Clock()
        pygame.event.clear()
        print(f"\nVán {game+1}/{n_games} — Dùng A/D hoặc <-/-> để di chuyển, SPACE để bắn, ESC để thoát")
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
    print(f"Kết quả Human:")
    for i, r in enumerate(results):
        print(f"  Ván {i+1}: {r:.0f}")
    print(f"  Trung bình: {np.mean(results):.0f}")
    print(f"{'='*40}")

play()