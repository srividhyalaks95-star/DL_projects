import torch
import torch.nn as nn

from homework.datasets.road_dataset import load_data
from homework.models import Detector
from homework.models import save_model



def train(
    model_name="detector",
    train_path="drive_data/train",
    val_path="drive_data/val",
    num_epoch=10,
    batch_size=128,
    lr=1e-3,
):

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )


    # -------------------------
    # Data
    # -------------------------

    train_loader = load_data(
        train_path,
        transform_pipeline="default",
        batch_size=batch_size,
        shuffle=True,
    )


    val_loader = load_data(
        val_path,
        transform_pipeline="default",
        batch_size=batch_size,
        shuffle=False,
    )


    # -------------------------
    # Model
    # -------------------------

    model = Detector(
        in_channels=3,
        num_classes=3
    )

    model = model.to(device)



    # -------------------------
    # Loss
    # -------------------------
    weights = torch.tensor(
        [0.2, 1.5, 1.5],
        device=device
    )

    segmentation_loss = nn.CrossEntropyLoss(weight=weights)
    depth_loss = nn.L1Loss()



    # -------------------------
    # Optimizer
    # -------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )



    # -------------------------
    # Training
    # -------------------------

    for epoch in range(num_epoch):

        model.train()

        running_loss = 0.0


        for batch in train_loader:


            images = batch["image"].to(device)

            target_mask = batch["track"].to(device)

            target_depth = batch["depth"].to(device)



            # Forward

            logits, pred_depth = model(images)



            # Segmentation loss

            loss_seg = segmentation_loss(
                logits,
                target_mask
            )


            # Depth loss

            loss_depth = depth_loss(
                pred_depth,
                target_depth
            )


            # Combined loss

            loss = (
                loss_seg
                +
                0.1 * loss_depth
            )


            optimizer.zero_grad()

            loss.backward()

            optimizer.step()


            running_loss += loss.item()



        train_loss = (
            running_loss /
            len(train_loader)
        )


        print(
            f"Epoch {epoch+1}/{num_epoch} "
            f"Loss: {train_loss:.4f}"
        )



        validate(
            model,
            val_loader,
            device
        )


        # save checkpoint

        save_model(model)



def validate(
    model,
    loader,
    device
):

    model.eval()

    total_seg_loss = 0


    seg_loss = nn.CrossEntropyLoss()


    with torch.no_grad():

        for batch in loader:

            images = batch["image"].to(device)

            mask = batch["track"].to(device)


            logits, depth = model(images)


            loss = seg_loss(
                logits,
                mask
            )


            total_seg_loss += loss.item()



    print(
        f"Validation segmentation loss: "
        f"{total_seg_loss / len(loader):.4f}"
    )



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--num_epoch", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)

    # optional: additional model hyperparamters
    # parser.add_argument("--num_layers", type=int, default=3)

    # pass all arguments to train
    train(**vars(parser.parse_args()))