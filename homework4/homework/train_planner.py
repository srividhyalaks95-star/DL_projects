"""
Usage:
    python3 -m homework.train_planner --your_args here
"""

print("Time to train")
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Initialize model
model = MLPPlanner(n_track=10, n_waypoints=3, hidden_dim=128)
model = model.to(device)

# Loss function (MSE for regression)
loss_fn = nn.MSELoss()

# Optimizer
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Load data
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Training loop
num_epochs = 50
for epoch in range(num_epochs):
    total_loss = 0
    
    for batch in train_loader:
        track_left = batch['track_left'].to(device)
        track_right = batch['track_right'].to(device)
        waypoints_gt = batch['waypoints'].to(device)  # Ground truth waypoints
        
        # Forward pass
        waypoints_pred = model(track_left, track_right)
        
        # Compute loss
        loss = loss_fn(waypoints_pred, waypoints_gt)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

# Save model
torch.save(model.state_dict(), 'mlp_planner.th')
