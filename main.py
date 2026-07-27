import argparse
import logging
import torch
from tqdm import tqdm

from utils import *
from model import Transformer
from utils.sample import EncodedTextDataloader, SimpleTextDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_PATH = "data/tinyshakes.txt"

CONFIG_SIMPLE = {
    "vocab_size": 65,
    "dims": 64,
    "num_heads": 4,
    "num_layers": 2,
    "dropout": 0,
    "context_len": 32,
    "batch_size": 16
}

CONFIG = {
    "vocab_size": 65,
    "dims": 384,
    "num_heads": 6,
    "num_layers": 6,
    "dropout": 0.1,
    "context_len": 256,
    "batch_size": 16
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


def training_loop(model, optimizer, criterion, dataloader, device, num_epochs=10):
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        progress = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        for x, y in progress:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output.view(-1, output.size(-1)), y.view(-1))
            loss.backward()

            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            total_loss += loss.item()
            progress.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(dataloader)
        logger.info(f'Epoch [{epoch + 1}/{num_epochs}], Average Loss: {avg_loss:.4f}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the mini-transformer.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override the batch size from the config.")
    args = parser.parse_args()

    # Load the text data
    text_data = load_text_file(DATA_PATH)
    logger.info("Loaded text data:")
    logger.info(text_data[:100])  # Log the first 100 characters of the loaded text

    device = get_device()
    logger.info("Using device: %s", device)

    # Initialize the encoder/decoder with the loaded text
    encoder_decoder = EncodeDecode(text_data)

    logger.info("Vocabulary size: %s", encoder_decoder.get_vocab_size())
    logger.info("=" * 50)


    x, y = next(batch_sample(text_data, context_len=256))
    x = torch.tensor(encoder_decoder.encode(x)).unsqueeze(0)  # Add batch dimension
    y = torch.tensor(encoder_decoder.encode(y)).unsqueeze(0)  # Add batch dimension
    logger.info("Sampled input batch shape: %s", x.shape)
    logger.info("Sampled target batch shape: %s", y.shape)

    logger.debug("Sampled input batch: %s", x)
    logger.debug("Sampled target batch: %s", y)


    model = Transformer(**CONFIG).to(device)
    param_groups = build_param_groups(model, weight_decay=0.1)
    optimizer = torch.optim.AdamW(param_groups, lr=0.001, betas=(0.9, 0.95))
    criterion = torch.nn.CrossEntropyLoss()

    # _overfit_batch(model, optimizer, criterion, x, y, device, num_epochs=300)

    config = CONFIG

    batch_size = args.batch_size if args.batch_size is not None else config["batch_size"]
    logger.info("Using batch size: %s", batch_size)

    train_dataset = SimpleTextDataset(text_data, context_len=config["context_len"])
    train_dataloader = EncodedTextDataloader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    training_loop(model, optimizer, criterion, train_dataloader, device, num_epochs=20)