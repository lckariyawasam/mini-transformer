import argparse
import logging
import torch
from tqdm import tqdm

from utils import load_text_file, CSVLogger
from model import Transformer
from utils.sample import get_train_test_dataloaders
from trainer.lr_schedule import get_lr_scheduler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# Set a fixed random seed for reproducibility
torch.manual_seed(23)

DATA_PATH = "data/tinyshakes.txt"

CONFIG_SIMPLE = {
    "vocab_size": 65,
    "dims": 64,
    "num_heads": 4,
    "num_layers": 2,
    "dropout": 0,
    "context_len": 32,
    "batch_size": 16,
    "num_epochs": 20
}

CONFIG = {
    "vocab_size": 65,
    "dims": 384,
    "num_heads": 6,
    "num_layers": 6,
    "dropout": 0.1,
    "context_len": 256,
    "batch_size": 16,
    "num_epochs": 20
}

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def build_param_groups(model, weight_decay=0.1):
    """Split params into decay (2D weights) and no-decay (biases, norms) groups."""
    decay, no_decay = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay.append(param)
        else:
            no_decay.append(param)

    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _overfit_batch(model, optimizer, criterion, x, y, device, num_epochs=300):
    model.train()
    x, y = x.to(device), y.to(device)
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output.view(-1, output.size(-1)), y.view(-1))
        loss.backward()
        optimizer.step()

        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')


def training_loop(model, optimizer, criterion, lr_scheduler, train_dataloader, test_dataloader, device, num_epochs=10, metrics_logger=None):
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        progress = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        for x, y in progress:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(x)
            loss = criterion(output.view(-1, output.size(-1)), y.view(-1))
            loss.backward()

            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            lr_scheduler.step()  # Advance the LR schedule once per optimizer step

            total_loss += loss.item()
            progress.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_dataloader)
        logger.info(f'Epoch [{epoch + 1}/{num_epochs}], Average Loss: {avg_loss:.4f}, Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')


        # Evaluate on the test set
        model.eval()
        with torch.no_grad():
            total_test_loss = 0
            for x, y in test_dataloader:
                x, y = x.to(device), y.to(device)
                output = model(x)
                test_loss = criterion(output.view(-1, output.size(-1)), y.view(-1))
                total_test_loss += test_loss.item()

            avg_test_loss = total_test_loss / len(test_dataloader)
            logger.info(f'Epoch [{epoch + 1}/{num_epochs}], Average Test Loss: {avg_test_loss:.4f}')

        if metrics_logger is not None:
            metrics_logger.log(
                epoch=epoch + 1,
                train_loss=avg_loss,
                val_loss=avg_test_loss,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the mini-transformer.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override the batch size from the config.")
    args = parser.parse_args()

    # Load the text data
    data = load_text_file(DATA_PATH)
    logger.info("Loaded text data:")
    logger.info(data[:100])  # Log the first 100 characters of the loaded text

    device = get_device()
    logger.info("Using device: %s", device)

    model = Transformer(**CONFIG).to(device)
    param_groups = build_param_groups(model, weight_decay=0.1)
    optimizer = torch.optim.AdamW(param_groups, lr=0.001, betas=(0.9, 0.95))
    criterion = torch.nn.CrossEntropyLoss()

    # _overfit_batch(model, optimizer, criterion, x, y, device, num_epochs=300)

    config = CONFIG

    batch_size = args.batch_size if args.batch_size is not None else config["batch_size"]
    logger.info("Using batch size: %s", batch_size)

    train_dataloader, test_dataloader = get_train_test_dataloaders(
        data, test_size=0.1, context_len=config["context_len"], batch_size=batch_size
    )

    warm_up_steps = 100
    total_steps = config["num_epochs"] * len(train_dataloader)
    lr_scheduler = get_lr_scheduler(
        optimizer, warm_up_steps=warm_up_steps, total_steps=total_steps, eta_min=1e-8
    )

    metrics_logger = CSVLogger(config={**config, "batch_size": batch_size, "device": str(device)})
    logger.info("Logging metrics to: %s", metrics_logger.path)
    logger.info("Logging config to: %s", metrics_logger.config_path)

    training_loop(
        model,
        optimizer,
        criterion,
        lr_scheduler,
        train_dataloader,
        test_dataloader,
        device,
        num_epochs=config["num_epochs"],
        metrics_logger=metrics_logger,
    )