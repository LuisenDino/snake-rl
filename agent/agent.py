import random

import torch
import torch.nn as nn
import torch.optim as optim

from agent.model import DQN
from agent.replay_memory import ReplayMemory

class Agent:
    def __init__(
        self, 
        input_size=11, 
        hidden_size=256, 
        output_size=3, 
        lr=0.001, 
        gamma=0.9, 
        memory_capacity=100_000, 
        batch_size=32, 
        target_update_interval=1000
    ):
        self.gamma = gamma # Factor de descuento
        self.batch_size = batch_size

        self.target_update_interval = (target_update_interval)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = DQN(
            input_size,
            hidden_size,
            output_size
        ).to(self.device)

        # Crear la red objetivo (target network) para estabilizar el entrenamiento. La red objetivo se actualiza menos frecuentemente que la red de política.
        self.target_net = DQN(
            input_size,
            hidden_size,
            output_size
        ).to(self.device)

        # Cargar los pesos de la red de política en la red objetivo.
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr, weight_decay=1e-4)

        self.criterion = nn.SmoothL1Loss()  # Huber loss, menos sensible a los outliers que MSE. Utiliza el error L1 (lineal) y L2 cuadrático para estabilizar

        self.memory = ReplayMemory(capacity=memory_capacity)

        self.training_step = 0  # Contador de pasos

    def select_action(self, state, epsilon):
        """
        Seleccion por Epsilon-Greedy
        Permite decidir entre explorar (seleccionar una acción aleatoria) 
        o explotar (seleccionar la mejor acción conocida) según el valor de epsilon.
        """
        # Exploración:
        if random.random() < epsilon:
            return random.randrange(3)

        # Explotación:
        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)  # Agregar dimensión de batch

        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
            # Seleccionar la acción con el valor Q más alto
            action = q_values.argmax(dim=1).item()  

            return action

    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    def train_step(self):
        if len(self.memory) < self.batch_size:
            # No hay suficientes transiciones en la memoria para realizar un entrenamiento
            return None

        transitions = self.memory.sample(self.batch_size)

        states = torch.tensor(
            [t.state for t in transitions],
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.tensor(
            [t.action for t in transitions],
            dtype=torch.long,
            device=self.device
        )

        rewards = torch.tensor(
            [t.reward for t in transitions],
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.tensor(
            [t.next_state for t in transitions],
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.tensor(
            [t.done for t in transitions],
            dtype=torch.bool,
            device=self.device
        )

        # Calcular los valores Q actuales
        current_q = self.policy_net(states)

        predicted_q = current_q.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target_net(next_states)

            max_next_q = next_q.max(dim=1).values

            # Ecuación de Bellman
            target_q = rewards + (1 - dones.float()) * self.gamma * max_next_q

        # Calcular la pérdida
        loss = self.criterion(predicted_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()

        # Clipping de gradientes para evitar explosión de gradientes
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)

        self.optimizer.step()

        self.training_step += 1

        if self.training_step % self.target_update_interval == 0:
            # Actualizar la red objetivo
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()