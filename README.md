# Snake RL

Implementacion de Snake y un agente de aprendizaje por refuerzo basado en Deep Q-Network (DQN), con memoria de repeticion y red objetivo.

## Requisitos

- Python 3.12 o posterior
- Poetry

Las dependencias del proyecto son PyTorch, NumPy y Matplotlib. El agente usa CUDA automaticamente si esta disponible; de lo contrario, usa CPU.

## Instalacion

Desde la raiz del proyecto:

```powershell
poetry install
```

## Uso

Ejecuta una demostracion del entorno con acciones aleatorias:

```powershell
poetry run python main.py
```

Entrena el agente (1000 episodios por defecto):

```powershell
poetry run python -m training.train
```

El entrenamiento guarda checkpoints en `models/`, los pesos finales en `models/final_policy_net.pth` y las metricas en `results/`.

Evalua el modelo final:

```powershell
poetry run python -m evaluation.evaluate
```

La evaluacion requiere que exista `models/final_policy_net.pth`. Muestra cinco episodios de forma interactiva y solicita pulsar Enter entre episodios.

Los scripts de prueba pueden ejecutarse individualmente desde la raiz:

```powershell
poetry run python test_model.py
poetry run python test_agent.py
poetry run python test_training.py
```

## Estructura

- `env/`: entorno y reglas de Snake.
- `agent/`: agente DQN, modelo, memoria de repeticion y entrenador.
- `training/`: ciclo de entrenamiento y generacion de metricas.
- `evaluation/`: evaluacion interactiva de la politica guardada.
- `models/`: pesos de la politica y checkpoints.
- `results/`: metricas del entrenamiento.