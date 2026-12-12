import torch
from agent.model import DQN

# Crear el modelo DQN
model = DQN()

# Definir un estado de ejemplo
# state = torch.tensor(
#     [0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0],
#     dtype=torch.float32
# )

batch = torch.rand(32, 11)  # Batch of 32 states, each with 11 features

output = model(batch)

print("Input shape:", batch.shape)
print("Output shape:", output.shape)
print("Q-values:", output)


# obtener la acción con el valor Q más alto
action = torch.argmax(output).item()

print("Selected action:", action)

