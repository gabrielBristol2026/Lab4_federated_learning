import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Set seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# --- 1. Data Generation ---
def generate_data(num_samples=100):
    """Generates synthetic data: y = 2x + 1 + noise"""
    X = torch.rand(num_samples, 1)
    y = 2 * X + 1 + torch.randn(num_samples, 1) * 0.1
    return X, y

# --- 2. Model Definition ---
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

# --- 3. Federated Learning Components ---

def local_train(global_model_state, X, y, epochs=5, lr=0.01):
    """
    Simulates local training on a client device.
    1. Loads the global model state.
    2. Trains on local data.
    3. Returns the updated local model state.
    """
    # Create a local model and load the global weights
    local_model = SimpleModel()
    local_model.load_state_dict(global_model_state)
    
    optimizer = optim.SGD(local_model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    local_model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        predictions = local_model(X)
        loss = criterion(predictions, y)
        loss.backward()
        optimizer.step()
    
    return local_model.state_dict()

def federated_averaging(local_states):
    """
    Aggregates weights from multiple clients by averaging them.
    This is the 'Server' step in FedAvg.
    """
    avg_state = {}
    for key in local_states[0].keys():
        # Stack the same parameter from all clients and take the mean
        avg_state[key] = torch.stack([state[key] for state in local_states]).mean(dim=0)
    return avg_state

# --- 4. Main Simulation ---
print("--- Starting PyTorch Federated Learning Simulation ---")

# Setup Global Model
global_model = SimpleModel()
X_all, y_all = generate_data(300)

# Split data among 3 clients (Data Silos)
clients_data = [
    (X_all[0:100], y_all[0:100]),
    (X_all[100:200], y_all[100:200]),
    (X_all[200:300], y_all[200:300])
]

num_rounds = 10
criterion = nn.MSELoss()

for r in range(num_rounds):
    local_updates = []
    
    # Each client trains locally starting from the current global model
    for X_client, y_client in clients_data:
        local_state = local_train(global_model.state_dict(), X_client, y_client)
        local_updates.append(local_state)
    
    # Server aggregates updates using Federated Averaging
    new_global_state = federated_averaging(local_updates)
    global_model.load_state_dict(new_global_state)
    
    # Evaluate Global Model
    global_model.eval()
    with torch.no_grad():
        predictions = global_model(X_all)
        loss = criterion(predictions, y_all)
        print(f"Round {r+1}/{num_rounds} - Global Loss: {loss.item():.4f}")

# Final Results
w = global_model.linear.weight.item()
b = global_model.linear.bias.item()
print(f"\nFinal Global Model: y = {w:.2f}x + {b:.2f}")
print("Target Model: y = 2.00x + 1.00")
