import argparse
import logging
import torch

from utils import load_text_file, CSVLogger
from model import Transformer
from utils.sample import get_train_test_dataloaders
from trainer import get_lr_scheduler, training_loop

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the mini-transformer.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override the batch size from the config.")
    parser.add_argument("--num-epochs", type=int, default=None,
                        help="Override the number of epochs from the config.")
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

    num_epochs = args.num_epochs if args.num_epochs is not None else config["num_epochs"]
    logger.info("Using number of epochs: %s", num_epochs)

    train_dataloader, test_dataloader = get_train_test_dataloaders(
        data, test_size=0.1, context_len=config["context_len"], batch_size=batch_size
    )

    warm_up_steps = 100
    total_steps = num_epochs * len(train_dataloader)
    lr_scheduler = get_lr_scheduler(
        optimizer, warm_up_steps=warm_up_steps, total_steps=total_steps, eta_min=1e-8
    )

    metrics_logger = CSVLogger(config={**config, "batch_size": batch_size, "num_epochs": num_epochs, "device": str(device)})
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
        num_epochs=num_epochs,
        metrics_logger=metrics_logger,
    )


    ## Generate some text after training
    starting_text = "ROMEO: "
    starting_text_encoded = train_dataloader.dataset.encoder_decoder.encode(starting_text)
    starting_text_tensor = torch.tensor([starting_text_encoded], device=device)
    print("Starting text:", starting_text)
    print("Encoded starting text:", starting_text_encoded)

    ## Print the generated text
    character_generator = model.generate(starting_text_tensor, max_new_tokens=500)
    for character_token in character_generator:
        character_token = character_token.item()
        character = train_dataloader.dataset.encoder_decoder.decode([character_token])
        print(character, end="", flush=True)