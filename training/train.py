import csv
import random

from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from agent.agent import Agent
from env.snake_env import SnakeEnv

# ---------------------------------------
# Configuración del entorno y del agente
# ---------------------------------------

EPISODES = 1000
MAX_STEPS = 1000

INITIAL_EPSILON = 1.0
MIN_EPSILON = 0.01
EPSILON_DECAY = 0.995

BATCH_SIZE = 64
MEMORY_CAPACITY = 100_000

LR = 0.001
GAMMA = 0.9

TARGET_UPDATE_INTERVAL = 100

LOG_INTERVAL = 10 # Para guardar datos
SAVE_INTERVAL = 100 # Para guardar el modelo

MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42 # Reproducibilidad

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------------------------------------
# Inicialización del entorno y del agente
# ---------------------------------------

env = SnakeEnv(width=10, height=10)

agent = Agent(
    input_size=11,
    hidden_size=256,
    output_size=3,
    lr=LR,
    gamma=GAMMA,
    memory_capacity=MEMORY_CAPACITY,
    batch_size=BATCH_SIZE,
    target_update_interval=TARGET_UPDATE_INTERVAL
)

# ---------------------------------------
# Metricas de entrenamiento
# ---------------------------------------

scores = []
rewards_history = []
losses_history = []
steps_history = []
epsilon_history = []

epsilon = INITIAL_EPSILON

# ---------------------------------------
# Training loop
# ---------------------------------------

for episode in range(1, EPISODES + 1):
    state = env.reset()

    total_reward = 0
    episode_losses = []

    steps = 0
    done = False

    while not done and steps < MAX_STEPS:

        # seleccionar acción
        action = agent.select_action(state, epsilon)

        # ejecutar acción en el entorno
        next_state, reward, done, score = env.step(action)

        steps += 1

        agent.remember(state, action, reward, next_state, done)

        # Entrenamiento del agente
        loss = agent.train_step()

        if loss is not None:
            episode_losses.append(loss)

        # Actualizar el estado actual
        state = next_state

        total_reward += reward

    # Metricas de episodio
    scores.append(score)
    rewards_history.append(total_reward)
    steps_history.append(steps)

    average_loss = (sum(episode_losses) / len(episode_losses)) if episode_losses else 0.0

    losses_history.append(average_loss)
    epsilon = max(MIN_EPSILON, epsilon * EPSILON_DECAY)

    epsilon_history.append(epsilon)

    # Performance reciente
    recent_scores = scores[-100:]

    average_score = sum(recent_scores) / len(recent_scores)

    # Logging
    if episode % LOG_INTERVAL == 0:
        print(
            f"Episode {episode}/{EPISODES} | "
            f"Score: {score} | "
            f"Total Reward: {total_reward:.2f} | "
            f"Steps: {steps} | "
            f"Average Loss: {average_loss:.4f} | "
            f"Epsilon: {epsilon:.4f} | "
            f"Average Score (last 100): {average_score:.2f}"
        )

    # Guardar modelo
    if episode % SAVE_INTERVAL == 0:
        checkpoint = {
            "episode": episode,
            "policy_net": agent.policy_net.state_dict(),
            "target_net": agent.target_net.state_dict(),
            "optimizer": agent.optimizer.state_dict(),
            "epsilon": epsilon,
            "scores": scores,
        }

        torch.save(checkpoint, MODEL_DIR / f"checkpoint_{episode}.pth")

# ---------------------------------------
# Guardar métricas en CSV
# ---------------------------------------

torch.save(
    agent.policy_net.state_dict(),
    MODEL_DIR / "final_policy_net.pth"
)

# ---------------------------------------
# Guardar métricas en CSV
# ---------------------------------------
csv_path = RESULTS_DIR / "training_metrics.csv"
with open(csv_path, mode='w', newline='') as file:
    writer = csv.writer(file)

    writer.writerow(["episode", "score", "total_reward", "steps", "average_loss", "epsilon"])

    for i in range(EPISODES):
        writer.writerow([
            i + 1,
            scores[i],
            rewards_history[i],
            steps_history[i],
            losses_history[i],
            epsilon_history[i]
        ])

# ---------------------------------------
# Graficar métricas
# ---------------------------------------

fig, axs = plt.subplots(2, 2, figsize=(12, 10))

# Score
axs[0, 0].plot(scores, label='Score', color='blue')
axs[0, 0].set_title('Score per Episode')
axs[0, 0].set_xlabel('Episode')
axs[0, 0].set_ylabel('Score')

# Promedio movil del score
window_size = 50

if len(scores) >= window_size:
    moving_avg_scores = np.convolve(scores, np.ones(window_size)/window_size, mode='valid')
    axs[0, 0].plot(range(window_size - 1, EPISODES), moving_avg_scores, label='Moving Avg Score', color='orange')

# Recompensa total
axs[0, 1].plot(rewards_history, label='Total Reward', color='green')
axs[0, 1].set_title('Total Reward per Episode')
axs[0, 1].set_xlabel('Episode')
axs[0, 1].set_ylabel('Total Reward')

# Pérdida
axs[1, 0].plot(losses_history, label='Average Loss', color='red')
axs[1, 0].set_title('Average Loss per Episode')
axs[1, 0].set_xlabel('Episode')
axs[1, 0].set_ylabel('Average Loss')

# Epsilon
axs[1, 1].plot(epsilon_history, label='Epsilon', color='purple')
axs[1, 1].set_title('Epsilon Decay')
axs[1, 1].set_xlabel('Episode')
axs[1, 1].set_ylabel('Epsilon')

plt.tight_layout()

plt.savefig(RESULTS_DIR / "training_metrics.png")
plt.show()

print(f"Training completed. Metrics saved to {csv_path} and plots saved to {RESULTS_DIR / 'training_metrics.png'}.")