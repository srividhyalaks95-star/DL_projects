import torch
import torch.nn as nn

from homework.datasets.classification_dataset import load_data
from homework.models import Classifier
from homework.models import save_model


def train(
    model_name="classifier",
    train_path="classification_data/train",
    val_path="classification_data/val",
    num_epoch=10,
    batch_size=128,
    lr=1e-3,
):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = load_data(
        train_path,
        transform_pipeline="aug",
        shuffle=True,
        batch_size=batch_size,
    )

    val_loader = load_data(
        val_path,
        transform_pipeline="default",
        shuffle=False,
        batch_size=batch_size,
    )

    model = Classifier().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
    )

    for epoch in range(num_epoch):

        ########################
        # Training
        ########################

        model.train()

        train_loss = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            loss = criterion(logits, labels)

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        ########################
        # Validation
        ########################

        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                logits = model(images)

                pred = logits.argmax(dim=1)

                correct += (pred == labels).sum().item()

                total += labels.size(0)

        acc = 100 * correct / total

        print(
            f"Epoch {epoch+1:02d} | "
            f"Loss {train_loss/len(train_loader):.4f} | "
            f"Val Acc {acc:.2f}%"
        )

    save_model(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--num_epoch", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)

    # optional: additional model hyperparamters
    # parser.add_argument("--num_layers", type=int, default=3)

    # pass all arguments to train
    train(**vars(parser.parse_args()))