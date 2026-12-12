from agent.agent import Agent

agent = Agent(
    batch_size=4,
    memory_capacity=1000,
    target_update_interval=5
)

for i in range(10):
    state = [0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0]

    next_state = [0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0]

    action = i % 3 # acciones cíclicas: 0, 1, 2

    reward = 10 if i % 3 == 0 else -0.1
    done = False

    agent.remember(state, action, reward, next_state, done)


print("Memory size:", len(agent.memory))

# Epsilon-greedy 
action = agent.select_action(state=[0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0], epsilon=0.5)

print("Selected action:", action)

for i in range(10):
    loss = agent.train_step()
    print(f"Training step {i + 1}, Loss: {loss}")

print("Total training steps:", agent.training_step)
print("Device:", agent.device)
