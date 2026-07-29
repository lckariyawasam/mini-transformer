import logging
import torch
from torch.utils.data import Dataset, DataLoader
from .encode_decode import EncodeDecode
from .train_test_split import train_test_split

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


def get_train_test_dataloaders(data, test_size=0.1, context_len=256, batch_size=16):
    """
    Splits the data into training and testing sets, and returns DataLoaders for both.

    Parameters:
    - data: The data to be split (list or array-like).
    - test_size: The proportion of the dataset to include in the test split (default is 0.1).
    - context_len: The length of the context window for each sample (default is 256).
    - batch_size: The number of samples per batch (default is 16).

    Returns:
    - train_dataloader: DataLoader for the training data.
    - test_dataloader: DataLoader for the testing data.
    """
    train_data, test_data = train_test_split(data, test_size=test_size)

    full_encoder_decoder = EncodeDecode(data)  # Create a single encoder/decoder for the entire dataset

    train_dataset = SimpleTextDataset(train_data, context_len, full_encoder_decoder)
    train_dataloader = EncodedTextDataloader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    test_dataset = SimpleTextDataset(test_data, context_len, full_encoder_decoder)
    test_dataloader = EncodedTextDataloader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=True)

    return train_dataloader, test_dataloader


class SimpleTextDataset(Dataset):
    """
    A simple dataset for character-level text data. It encodes the text into integer indices using an encoder/decoder.
    Each sample consists of a context window of characters and the corresponding target characters (next character in the sequence).
    """
    def __init__(self, data, context_len=256, encoder_decoder=None):
        self.data = data
        self.context_len = context_len
        if encoder_decoder is not None: 
            # Allow passing a custom encoder_decoder instance
            # This is used since the same encoder_decoder instance  
            # should be used in the training loop for training and
            # validation, so we want to avoid re-encoding the data
            self.encoder_decoder = encoder_decoder
        else:
            self.encoder_decoder = EncodeDecode(data)

        # Encode the whole corpus once up front. Sliding windows overlap heavily,
        # so encoding per-item would re-encode each character ~context_len times
        # every epoch. Cache it as int16 (char-level vocab is tiny) and cast the
        # sliced view to long on demand in __getitem__.
        self.encoded = torch.tensor(self.encoder_decoder.encode(data), dtype=torch.int16)

    def __len__(self):
        # nanoGPT-style: an "epoch" is a fixed number of random-offset draws
        # rather than every character offset. Size it to ~one corpus-worth of
        # tokens (each window covers context_len tokens), so we sample about as
        # much data per epoch as the corpus holds -- just randomly, not strided.
        return len(self.data) // self.context_len

    def __getitem__(self, idx):
        # idx is ignored: draw a random start offset into the corpus so each
        # window is independent and batches are decorrelated (no shuffle needed).
        i = torch.randint(0, len(self.encoded) - self.context_len, (1,)).item()
        x = self.encoded[i:i + self.context_len].long()
        y = self.encoded[i + 1:i + self.context_len + 1].long()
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