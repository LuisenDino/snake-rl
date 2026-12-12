import torch
import time

from agent.agent import Agent
from env.snake_env import SnakeEnv

MODEL_PATH = "models/final_policy_net.pth"

EPISODES = 5
MAX_STEPS = 1000
RENDER_DELAY = 0.15 #Segundos entre movimientos

def evaluate():
    env = SnakeEnv(width=20, height=20)

    agent = Agent()

    state_dict = torch.load(MODEL_PATH, map_location=agent.device, weights_only=True)

    agent.policy_net.load_state_dict(state_dict)
    agent.policy_net.eval()

    scores = []
    total_steps = 0

    for episode in range(1, EPISODES + 1):

        state = env.reset()

        done = False
        steps = 0
        env.render()

        while not done and steps < MAX_STEPS:
            action = agent.select_action(state, epsilon=0.0)  # No exploration during evaluation

            state, reward, done, score = env.step(action)

            steps += 1

            # Mostrar tablero
            print("\033[H\033[J", end="")  # Limpiar consola
            print(f"Episodio: {episode}/{EPISODES}")
            print(f"Pasos: {steps} | Puntaje: {score}")

            env.render()
            time.sleep(RENDER_DELAY)

        scores.append(score)

        print("\n¡Episodio terminado!")
        print(f"Puntaje final: {score}")
        print(f"Pasos realizados: {steps}")

        input("\nPresiona ENTER para continuar...")
        
        total_steps += steps

        print(f"Episode {episode}: Score={score}, Steps={steps}")

    average_score = sum(scores) / len(scores)
    print("\nResultados")
    print("-------------------")
    print(f"Average Score: {average_score:.2f}")
    print(f"Best Score: {max(scores)}")
    print(f"Worst Score: {min(scores)}")
    print(f"Average Steps per Episode: {total_steps / EPISODES:.2f}")

if __name__ == "__main__":
    evaluate()