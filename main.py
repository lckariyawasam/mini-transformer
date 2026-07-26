import logging
import torch

from utils import *
from model import Transformer

DATA_PATH = "data/tinyshakes.txt"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


CONFIG_SIMPLE = {
    "vocab_size": 65,
    "dims": 64,
    "num_heads": 4,
    "num_layers": 2,
    "dropout": 0,
    "context_len": 32
}

CONFIG = {
    "vocab_size": 65,
    "dims": 384,
    "num_heads": 6,
    "num_layers": 6,
    "dropout": 0.1,
    "context_len": 256
}

def _overfit_batch(model, optimizer, criterion, x, y, num_epochs=300):
    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output.view(-1, output.size(-1)), y.view(-1))
        loss.backward()
        optimizer.step()

        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')


if __name__ == "__main__":
    # Load the text data
    text_data = load_text_file(DATA_PATH)
    logger.info("Loaded text data:")
    logger.info(text_data[:100])  # Log the first 100 characters of the loaded text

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


    model = Transformer(**CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()

    _overfit_batch(model, optimizer, criterion, x, y, num_epochs=300)