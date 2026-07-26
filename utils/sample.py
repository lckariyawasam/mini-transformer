import logging
import torch
from torch.utils.data import Dataset, DataLoader
from .encode_decode import EncodeDecode

logger = logging.getLogger(__name__)


def batch_sample(data, context_len=256):
    """
    Generates batches of data for training.
    Each batch consists of a sequence of input data and the corresponding target data (next token in the sequence).
    """
    for i in range(0, len(data) - 1, context_len):
        x = data[i:i + context_len]
        y = data[i + 1:i + context_len + 1]
        if len(x) < context_len:
            ## Pad the last batch if it's smaller than the batch size
            x = x + " " * (context_len - len(x))  # Assuming 0 is the padding token
            y = y + " " * (context_len - len(y))  # Assuming 0 is the padding token
        yield x, y


class SimpleTextDataset(Dataset):
    def __init__(self, data, context_len=256):
        self.data = data
        self.context_len = context_len
        self.encoder_decoder = EncodeDecode(data)

    def __len__(self):
        return len(self.data) - self.context_len

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.context_len]
        y = self.data[idx + 1:idx + self.context_len + 1]
        if len(x) < self.context_len:
            ## Pad the last batch if it's smaller than the batch size
            x = x + " " * (self.context_len - len(x))  # Assuming 0 is the padding token
            y = y + " " * (self.context_len - len(y))  # Assuming 0 is the padding token

        x = torch.tensor(self.encoder_decoder.encode(x), dtype=torch.long)
        y = torch.tensor(self.encoder_decoder.encode(y), dtype=torch.long)
        return x, y


class EncodedTextDataloader(DataLoader):
    def __init__(self, dataset, batch_size=1, shuffle=False, drop_last=False, **kwargs):
        super().__init__(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, **kwargs)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    # Example usage of batch_sample
    # sample_data = list(range(38))
    sample_data = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum."
    batch_size = 8

    # Example usage of SimpleTextDataset and EncodedTextDataloader
    dataset = SimpleTextDataset(sample_data, context_len=128)
    dataloader = EncodedTextDataloader(dataset, batch_size=16, shuffle=False, drop_last=False)

    
    logger.info("Generating batches:")


    logger.info("Iterating through dataloader:")
    for batch_num, (input_batch, target_batch) in enumerate(dataloader):
        logger.info("Batch %d:", batch_num + 1)
        logger.info("Input: %s", input_batch.shape)
        logger.info("Target: %s", target_batch.shape)
        logger.info("=" * 50)   