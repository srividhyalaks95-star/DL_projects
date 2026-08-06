"""
Usage:
    python3 -m homework.train_planner --your_args here
"""

print("Time to train")
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from homework.datasets.road_dataset import RoadDataset
from homework.models import MLPPlanner, TransformerPlanner, CNNPlanner

def train(
    model_name: str,
    transform_pipeline: str,
    num_workers: int,
    lr: float,
    batch_size: int,
    num_epoch: int,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """
    Train a planner model.
    """
    
    # 1. Initialize model
    if model_name == "mlp_planner":
        model = MLPPlanner(n_track=10, n_waypoints=3, hidden_dim=128)
    elif model_name == "transformer_planner":
        model = TransformerPlanner(n_track=10, n_waypoints=3)
    elif model_name == "cnn_planner":
        model = CNNPlanner(n_waypoints=3)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model = model.to(device)
    
    # 2. Load dataset from drive_data/train
    train_dataset = RoadDataset(
        data_dir="drive_data/train",  # Path to training data
        transform_pipeline=transform_pipeline,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )
    
    # 3. Load validation dataset (optional, for monitoring)
    val_dataset = RoadDataset(
        data_dir="drive_data/val",  # Path to validation data
        transform_pipeline=transform_pipeline,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    # 4. Loss and optimizer
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 5. Training loop
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"LR: {lr}, Batch Size: {batch_size}, Epochs: {num_epoch}")
    print(f"{'='*60}\n")
    
    for epoch in range(num_epoch):
        # Training phase
        total_loss = 0
        num_batches = 0
        model.train()
        
        for batch in train_loader:
            # Get data
            if transform_pipeline == "state_only":
                track_left = batch['track_left'].to(device)
                track_right = batch['track_right'].to(device)
                waypoints_gt = batch['waypoints'].to(device)
                waypoints_pred = model(track_left, track_right)
            
            else:  # image_only or other
                image = batch['image'].to(device)
                waypoints_gt = batch['waypoints'].to(device)
                waypoints_pred = model(image)
            
            # Compute loss
            loss = loss_fn(waypoints_pred, waypoints_gt)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        train_loss = total_loss / num_batches
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                if transform_pipeline == "state_only":
                    track_left = batch['track_left'].to(device)
                    track_right = batch['track_right'].to(device)
                    waypoints_gt = batch['waypoints'].to(device)
                    waypoints_pred = model(track_left, track_right)
                else:
                    image = batch['image'].to(device)
                    waypoints_gt = batch['waypoints'].to(device)
                    waypoints_pred = model(image)
                
                loss = loss_fn(waypoints_pred, waypoints_gt)
                val_loss += loss.item()
                val_batches += 1
        
        val_loss = val_loss / val_batches
        
        print(f"Epoch {epoch+1:3d}/{num_epoch} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
    
    # 6. Save model
    import os
    os.makedirs("models", exist_ok=True)
    save_path = f"models/{model_name}_{transform_pipeline}_lr{lr}.th"
    torch.save(model.state_dict(), save_path)
    print(f"\nModel saved to {save_path}")
    
    return model