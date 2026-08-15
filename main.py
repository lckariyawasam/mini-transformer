import argparse
import logging
import os

import torch

from utils import load_config, load_text_file, save_checkpoint, CSVLogger, StreamingDecoder
from model import Transformer
from utils.sample import get_train_test_dataloaders
from trainer import get_lr_scheduler, training_loop

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# Set a fixed random seed for reproducibility
torch.manual_seed(23)

DEFAULT_CONFIG_PATH = "configs/config.yaml"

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
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH,
                        help="Path to the YAML config file.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override the batch size from the config.")
    parser.add_argument("--num-epochs", type=int, default=None,
                        help="Override the number of epochs from the config.")
    parser.add_argument("--data-path", type=str, default=None,
                        help="Override the training corpus path from the config.")
    parser.add_argument("--starting-text", type=str, default=None,
                        help="Override the generation prompt from the config.")
    parser.add_argument("--save-checkpoint", action="store_true",
                        help="Save a checkpoint to runs/checkpoint after training.")
    args = parser.parse_args()

    config = load_config(args.config)

    # Load the text data
    data_path = args.data_path if args.data_path is not None else config["data_path"]
    logger.info("Using data path: %s", data_path)
    data = load_text_file(data_path)
    logger.info("Loaded text data:")
    logger.info(data[:100])  # Log the first 100 characters of the loaded text

    device = get_device()
    logger.info("Using device: %s", device)

    batch_size = args.batch_size if args.batch_size is not None else config["batch_size"]
    logger.info("Using batch size: %s", batch_size)

    num_epochs = args.num_epochs if args.num_epochs is not None else config["num_epochs"]
    logger.info("Using number of epochs: %s", num_epochs)

    temperature = config.get("temperature", 1.0)
    logger.info("Using sampling temperature: %s", temperature)

    # Mixed precision is a large win on CUDA and unhelpful-to-harmful elsewhere
    amp = config.get("amp", device.type == "cuda")
    logger.info("Using mixed precision (fp16): %s", amp)

    # The dataloaders own the tokenizer: it has to be fit after the train/test
    # split so its merges never see held-out text.
    dataset_name = os.path.splitext(os.path.basename(data_path))[0]
    test_size = config.get("test_size", 0.1)
    train_dataloader, test_dataloader, tokenizer = get_train_test_dataloaders(
        data, config, dataset_name=dataset_name, test_size=test_size,
        context_len=config["context_len"], batch_size=batch_size,
    )

    # The tokenizer is the source of truth for vocab_size -- BPE training can
    # stop early and end up below the requested size, and the embedding table
    # has to match whatever it actually produced.
    config["vocab_size"] = tokenizer.get_vocab_size()
    logger.info("Using vocab size: %s", config["vocab_size"])

    model = Transformer(**config).to(device)
    param_groups = build_param_groups(model, weight_decay=0.1)
    optimizer = torch.optim.AdamW(param_groups, lr=0.001, betas=(0.9, 0.95))
    criterion = torch.nn.CrossEntropyLoss()

    # _overfit_batch(model, optimizer, criterion, x, y, device, num_epochs=300)

    warm_up_steps = 100
    total_steps = num_epochs * len(train_dataloader)
    lr_scheduler = get_lr_scheduler(
        optimizer, warm_up_steps=warm_up_steps, total_steps=total_steps, eta_min=1e-8
    )

    metrics_logger = CSVLogger(config={**config, "batch_size": batch_size, "num_epochs": num_epochs, "device": str(device), "amp": amp})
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
        amp=amp,
    )

    if args.save_checkpoint:
        # Named after the run so the checkpoint sits next to that run's metrics
        # CSV and config JSON.
        save_checkpoint(
            model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            config={**config, "batch_size": batch_size, "num_epochs": num_epochs},
            epoch=num_epochs,
            run_name=metrics_logger.run_name,
        )


    ## Generate some text after training
    # No trailing space: BPE attaches a leading space to the following word, so
    # " " on its own is a token the model almost never sees mid-text (0.3% of
    # the corpus) and conditioning on it derails the first few generated tokens.
    starting_text = args.starting_text if args.starting_text is not None else config["starting_text"]
    starting_text_encoded = tokenizer.encode(starting_text)
    starting_text_tensor = torch.tensor([starting_text_encoded], device=device)
    print("Starting text:", starting_text)
    print("Encoded starting text:", starting_text_encoded)

    ## Print the generated text. Tokens are decoded through a streaming decoder
    ## rather than one at a time: a BPE token is an arbitrary byte string that
    ## can end part-way through a multi-byte character.
    streaming_decoder = StreamingDecoder(tokenizer)
    token_generator = model.generate(starting_text_tensor, max_new_tokens=500, temperature=temperature)
    for token in token_generator:
        print(streaming_decoder.feed(token.item()), end="", flush=True)
    print(streaming_decoder.flush(), flush=True)