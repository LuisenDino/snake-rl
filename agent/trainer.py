import torch
import torch.nn as nn
import torch.optim as optim

from agent.model import DQN

class Trainer:
    def __init__(self, model: DQN, lr=0.001, gamma=0.9):
        self.model = model
        self.gamma = gamma

        # weights decay ayuda a reducir el overfitting, penalizando los pesos grandes en la red neuronal. 
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)

        # Error cuadrático medio (MSE)
        self.criterion = nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done):
        state = torch.tensor(
            state, 
            dtype=torch.float32
        ).unsqueeze(0)  # Agregar dimensión de batch

        next_state = torch.tensor(
            next_state, 
            dtype=torch.float32
        ).unsqueeze(0)  # Agregar dimensión de batch

        action = torch.tensor(
            [action],
            dtype=torch.long
        )

        reward = torch.tensor(
            [reward],
            dtype=torch.float32
        )

        done = torch.tensor(
            [done],
            dtype=torch.float32
        )

        q_values = self.model(state)

        predicted_q = q_values.gather(
            1,
            action.unsqueeze(1) 
        ).squeeze(1)

        with torch.no_grad():
            next_q_values = self.model(next_state)

            max_next_q = next_q_values.max(dim=1)[0]

            # Ecuación de Bellman para actualizar el valor Q
            target_q = reward + (1-done) * self.gamma * max_next_q

        loss = self.criterion(predicted_q, target_q)

        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()

        return loss.item()