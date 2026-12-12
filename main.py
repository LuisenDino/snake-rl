import random

from env.snake_env import SnakeEnv

env = SnakeEnv(width=10, height=10)

state = env.reset()

print("Initial State:", state)
print("State dimensions:", len(state))

env.render()  # Render the initial state of the environment

for step in range(20):
    action = random.randint(0, 2)  # Random action: 0=continue, 1=turn left, 2=turn right

    state, reward, done, info = env.step(action)

    print(f"Step {step + 1}: Action={action}, Reward={reward}, Done={done}, Score={info}")

    env.render()  # Render the state after each step

    if done:
        print("Game Over!")
        break