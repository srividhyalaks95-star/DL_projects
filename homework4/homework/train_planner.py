"""
Usage:
    python3 -m homework.train_planner --your_args here
"""

print("Time to train")
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from homework.datasets.road_dataset import load_data  # Import the helper function
from homework.models import MLPPlanner, TransformerPlanner, CNNPlanner
from homework.models import save_model

def train(
    model_name: str,
    transform_pipeline: str,
    num_workers: int,
    lr: float,
    batch_size: int,
    num_epoch: int,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Train a planner model."""
    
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
    
    # 2. Load datasets using the helper function
    train_loader = load_data(
        dataset_path="drive_data/train",
        transform_pipeline=transform_pipeline,
        return_dataloader=True,
        num_workers=num_workers,
        batch_size=batch_size,
        shuffle=True,
    )
    
    val_loader = load_data(
        dataset_path="drive_data/val",
        transform_pipeline=transform_pipeline,
        return_dataloader=True,
        num_workers=num_workers,
        batch_size=batch_size,
        shuffle=False,
    )
    
    # 3. Loss and optimizer
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 4. Training loop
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
            if transform_pipeline == "state_only":
                track_left = batch['track_left'].to(device)
                track_right = batch['track_right'].to(device)
                waypoints_gt = batch['waypoints'].to(device)
                waypoints_pred = model(track_left, track_right)
            else:  # "default" or other (includes image)
                image = batch['image'].to(device)
                waypoints_gt = batch['waypoints'].to(device)
                waypoints_pred = model(image)
            
            loss = loss_fn(waypoints_pred, waypoints_gt)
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
    
    save_model(model)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        choices=["mlp_planner", "transformer_planner", "cnn_planner"],
    )
    parser.add_argument(
        "--transform_pipeline",
        type=str,
        default="state_only",
        choices=["state_only", "default"],
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_epoch", type=int, default=50)

    args = parser.parse_args()

    train(
        model_name=args.model_name,
        transform_pipeline=args.transform_pipeline,
        num_workers=args.num_workers,
        lr=args.lr,
        batch_size=args.batch_size,
        num_epoch=args.num_epoch,
    )