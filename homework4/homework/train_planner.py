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
from homework.metrics import PlannerMetric


def masked_mse_loss(waypoints_pred, waypoints_gt, waypoints_mask, lateral_weight=1.0):
    """MSE loss over only valid (masked) waypoints, matching grader's masking behavior.

    lateral_weight > 1.0 up-weights the lateral (left/right) coordinate error relative
    to the longitudinal (forward) coordinate, useful when lateral error is the harder
    metric to hit.
    """
    mask = waypoints_mask[..., None].float()
    diff = (waypoints_pred - waypoints_gt) * mask
    sq_diff = diff ** 2

    if lateral_weight != 1.0:
        weights = torch.ones_like(sq_diff)
        weights[..., 1] = lateral_weight
        sq_diff = sq_diff * weights

    return sq_diff.sum() / mask.sum().clamp(min=1)


def train(
    model_name: str,
    transform_pipeline: str,
    num_workers: int,
    lr: float,
    batch_size: int,
    num_epoch: int,
    lateral_weight: float = 1.0,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Train a planner model."""
    
    # 1. Initialize model
    if model_name == "mlp_planner":
        model = MLPPlanner(n_track=10, n_waypoints=3, hidden_dim=256)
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
    
    # 3. Optimizer (masked MSE loss defined above, used to match grader's metric masking)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup_epochs = max(1, num_epoch // 20)

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, num_epoch - warmup_epochs)
        return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159265)).item())

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    
    # 4. Training loop
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"LR: {lr}, Batch Size: {batch_size}, Epochs: {num_epoch}")
    print(f"{'='*60}\n")
    
    best_lateral_error = float("inf")
    
    for epoch in range(num_epoch):
        # Training phase
        total_loss = 0
        num_batches = 0
        model.train()
        
        for batch in train_loader:
            waypoints_gt = batch['waypoints'].to(device)
            waypoints_mask = batch['waypoints_mask'].to(device)
            if transform_pipeline == "state_only":
                track_left = batch['track_left'].to(device)
                track_right = batch['track_right'].to(device)
                waypoints_pred = model(track_left, track_right)
            else:  # "default" or other (includes image)
                image = batch['image'].to(device)
                waypoints_pred = model(image)
            
            loss = masked_mse_loss(waypoints_pred, waypoints_gt, waypoints_mask, lateral_weight=lateral_weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        train_loss = total_loss / num_batches
        scheduler.step()
        
        # Validation phase - use PlannerMetric to match grader exactly
        model.eval()
        metric_computer = PlannerMetric()
        
        with torch.no_grad():
            for batch in val_loader:
                waypoints_gt = batch['waypoints'].to(device)
                waypoints_mask = batch['waypoints_mask'].to(device)
                if transform_pipeline == "state_only":
                    track_left = batch['track_left'].to(device)
                    track_right = batch['track_right'].to(device)
                    waypoints_pred = model(track_left, track_right)
                else:
                    image = batch['image'].to(device)
                    waypoints_pred = model(image)
                
                metric_computer.add(waypoints_pred, waypoints_gt, waypoints_mask)
        
        metrics = metric_computer.compute()
        
        print(
            f"Epoch {epoch+1:3d}/{num_epoch} | Train Loss: {train_loss:.6f} | "
            f"Lon Error: {metrics['longitudinal_error']:.4f} | "
            f"Lat Error: {metrics['lateral_error']:.4f}"
        )
        
        # Save the best model based on lateral error (harder metric to hit)
        if metrics["lateral_error"] < best_lateral_error:
            best_lateral_error = metrics["lateral_error"]
            save_model(model)
    
    print(f"\nBest lateral error: {best_lateral_error:.4f}")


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
    parser.add_argument("--lateral_weight", type=float, default=1.0)

    args = parser.parse_args()

    train(
        model_name=args.model_name,
        transform_pipeline=args.transform_pipeline,
        num_workers=args.num_workers,
        lr=args.lr,
        batch_size=args.batch_size,
        num_epoch=args.num_epoch,
        lateral_weight=args.lateral_weight,
    )