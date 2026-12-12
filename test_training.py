import torch

from agent.model import DQN
from agent.trainer import Trainer

model = DQN()

trainer = Trainer(model, lr=0.001, gamma=0.9)

state = [
    0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0
]

action = 0
reward = 10
next_state = [
    0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0
]

done = False

state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

with torch.no_grad():
    before = model(state_tensor)[0, action].item()

print("Q-value before training:", before)

loss = trainer.train_step(state, action, reward, next_state, done)  
print("Training loss:", loss)

with torch.no_grad():
    after = model(state_tensor)[0, action].item()

print("Q-value after training:", after)