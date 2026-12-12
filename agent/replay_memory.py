import random

from collections import deque, namedtuple

# Permite que la memoria sea más legible
Transition = namedtuple(
    'Transition', 
    (
        'state', # s
        'action', # a
        'reward', # r
        'next_state', # s'
        'done' # terminal
    )
)

class ReplayMemory:
    def __init__(self, capacity=100_000):
        # con deque maxlen=capacity, cuando se alcanza la capacidad máxima, los elementos más antiguos se eliminan automáticamente para dar cabida a los nuevos elementos.
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        transition = Transition(list(state), action, reward, list(next_state), done)
        self.memory.append(transition)

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)