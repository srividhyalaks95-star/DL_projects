import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models import Detector
from dataset import DetectionDataset
from metrics import ConfusionMatrix, AverageMeter
from utils import save_model



def train(
    epochs=50,
    batch_size=16,
    learning_rate=1e-3,
    device="cuda"
):

    device = torch.device(
        device if torch.cuda.is_available() else "cpu"
    )


    # ----------------------------
    # Dataset
    # ----------------------------

    train_dataset = DetectionDataset(
        split="train"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4
    )


    # ----------------------------
    # Model
    # ----------------------------

    model = Detector(
        in_channels=3,
        num_classes=3
    )

    model = model.to(device)


    # ----------------------------
    # Loss functions
    # ----------------------------

    seg_loss_fn = nn.CrossEntropyLoss()

    depth_loss_fn = nn.L1Loss()



    # ----------------------------
    # Optimizer
    # ----------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )



    # ----------------------------
    # Training loop
    # ----------------------------

    for epoch in range(epochs):

        model.train()

        total_loss = 0


        for batch in train_loader:


            images = batch["image"].to(device)

            masks = batch["mask"].to(device)

            depths = batch["depth"].to(device)



            # Forward

            logits, pred_depth = model(images)



            # Segmentation loss

            loss_seg = seg_loss_fn(
                logits,
                masks
            )


            # Depth loss

            loss_depth = depth_loss_fn(
                pred_depth,
                depths
            )


            # Combine losses

            loss = (
                loss_seg
                +
                loss_depth
            )



            # Backprop

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()



            total_loss += loss.item()



        avg_loss = total_loss / len(train_loader)


        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Loss: {avg_loss:.4f}"
        )



        # Save checkpoint

        save_model(
            model
        )



    return model



if __name__ == "__main__":

    train()