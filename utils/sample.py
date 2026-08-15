import logging
import torch
from torch.utils.data import Dataset, DataLoader
from .train_test_split import train_test_split
from .tokenizer import build_tokenizer
from .token_cache import encode_cached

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


def get_train_test_dataloaders(data, config=None, tokenizer=None, dataset_name="dataset",
                               test_size=0.1, context_len=256, batch_size=16):
    """
    Splits the data into training and testing sets, and returns DataLoaders for both.

    The tokenizer is built here rather than by the caller because it has to be
    fit on the training split only -- merges learned from held-out text would
    leak test-set statistics into the model's input representation. Both splits
    are then encoded with that same tokenizer so their ids mean the same thing.

    Parameters:
    - data: The data to be split (list or array-like).
    - config: The run config, used to build the tokenizer. Required unless a
      tokenizer is passed directly.
    - tokenizer: An already-built tokenizer to use instead of fitting one. Note
      that a tokenizer built elsewhere from the full corpus reintroduces the
      leak described above.
    - dataset_name: Used to name the saved tokenizer, as '<dataset_name>-<vocab_size>.json'.
    - test_size: The proportion of the dataset to include in the test split (default is 0.1).
    - context_len: The length of the context window for each sample (default is 256).
    - batch_size: The number of samples per batch (default is 16).

    The two loaders sample differently on purpose: training draws windows at
    random offsets (fresh every epoch), while validation walks a fixed,
    non-overlapping tiling so the loss is measured over the same tokens every
    time and is comparable across epochs and runs.

    Returns:
    - train_dataloader: DataLoader for the training data, random-offset windows.
    - test_dataloader: DataLoader for the testing data, deterministic
      non-overlapping windows in corpus order.
    - tokenizer: The tokenizer both splits were encoded with.
    """
    train_data, test_data = train_test_split(data, test_size=test_size)

    if tokenizer is None:
        if config is None:
            raise ValueError("Either a config (to build a tokenizer) or a tokenizer must be provided.")
        tokenizer = build_tokenizer(config, train_data, dataset_name=dataset_name)

    train_dataset = SimpleTextDataset(train_data, tokenizer, context_len,
                                      cache_name=f"{dataset_name}-train")
    train_dataloader = EncodedTextDataloader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # Validation walks the split with a stride equal to the context length: a
    # fixed, non-overlapping tiling. The final partial window is dropped (a
    # window needs context_len + 1 tokens), so up to context_len - 1 tail
    # tokens go unscored -- what matters is that the set is identical at every
    # eval for the losses to be comparable. drop_last=False keeps the last
    # partial *batch*, so the window set does not depend on batch_size; the
    # training loop weights each batch by its size to compensate.
    test_dataset = SimpleTextDataset(test_data, tokenizer, context_len, stride=context_len,
                                     cache_name=f"{dataset_name}-test")
    test_dataloader = EncodedTextDataloader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    logger.info(
        "Train: %d tokens, %d batches/epoch | validation: %d tokens, %d windows",
        len(train_dataset.encoded), len(train_dataloader),
        len(test_dataset.encoded), len(test_dataset),
    )

    return train_dataloader, test_dataloader, tokenizer


class SimpleTextDataset(Dataset):
    """
    A simple dataset for text data. It encodes the text into integer token ids using a tokenizer.
    Each sample consists of a context window of tokens and the corresponding target tokens (next token in the sequence).
    """
    def __init__(self, data, tokenizer, context_len=256, stride=None, cache_name=None):
        # The tokenizer is required rather than built here: the same instance has
        # to be shared by the training and validation datasets so their ids mean
        # the same thing, and so the corpus is only encoded once.
        #
        # stride=None keeps the random-offset behaviour (what training wants).
        # Setting a stride instead walks the corpus deterministically, window i
        # starting at i * stride -- with stride == context_len that is an exact
        # non-overlapping tiling, so validation loss is computed over the same
        # fixed set of tokens every epoch and is comparable run to run.
        self.context_len = context_len
        self.stride = stride
        self.tokenizer = tokenizer

        # Encode the whole corpus once up front. Sliding windows overlap heavily,
        # so encoding per-item would re-encode each character ~context_len times
        # every epoch. int32 holds any vocab we are likely to train; the sliced
        # view is cast to long on demand in __getitem__.
        #
        # Encoding is pure Python and takes minutes on a corpus the size of the
        # TinyStories slice, so the result is memoised to disk under `cache_name`
        # (keyed on the text and the tokenizer, so it can't go stale).
        self.encoded = encode_cached(
            data, self.tokenizer, name=cache_name or "corpus"
        )

    def __len__(self):
        if self.stride is None:
            # nanoGPT-style: an "epoch" is a fixed number of random-offset draws
            # rather than every token offset. Size it to ~one corpus-worth of
            # tokens (each window covers context_len tokens), so we sample about
            # as much data per epoch as the corpus holds -- just randomly, not
            # strided. Measured in *tokens*, not characters: with BPE the encoded
            # sequence is several times shorter than the raw text.
            return len(self.encoded) // self.context_len
        # Strided: count only the windows that have a full context *and* a
        # target token one position past the end (y is x shifted by one).
        last_start = len(self.encoded) - self.context_len - 1
        return max(0, last_start // self.stride + 1)

    def __getitem__(self, idx):
        if self.stride is None:
            # idx is ignored: draw a random start offset into the corpus so each
            # window is independent and batches are decorrelated (no shuffle needed).
            i = torch.randint(0, len(self.encoded) - self.context_len, (1,)).item()
        else:
            i = idx * self.stride
        x = self.encoded[i:i + self.context_len].long()
        y = self.encoded[i + 1:i + self.context_len + 1].long()
        return x, y


class EncodedTextDataloader(DataLoader):
    """DataLoader with GPU-friendly defaults.

    On CUDA, batches are collated in worker processes and staged in pinned
    memory so the host-to-device copy can overlap with compute. On CPU/MPS both
    settings are pure overhead (there is no separate device memory to stage
    into), so they default off.
    """

    def __init__(self, dataset, batch_size=1, shuffle=False, drop_last=False,
                 num_workers=None, pin_memory=None, **kwargs):
        on_cuda = torch.cuda.is_available()
        num_workers = 2 if num_workers is None and on_cuda else (num_workers or 0)
        pin_memory = on_cuda if pin_memory is None else pin_memory
        if num_workers > 0:
            # Respawning workers every epoch would re-fork the encoded corpus
            # each time for no benefit.
            kwargs.setdefault("persistent_workers", True)
        super().__init__(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                         num_workers=num_workers, pin_memory=pin_memory, **kwargs)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    # Example usage of batch_sample
    # sample_data = list(range(38))
    sample_data = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum."
    batch_size = 8

    # Example usage of SimpleTextDataset and EncodedTextDataloader
    from .bpe import BPETokenizer
    demo_tokenizer = BPETokenizer().train(sample_data, vocab_size=300, log_every=0)
    dataset = SimpleTextDataset(sample_data, demo_tokenizer, context_len=32)
    dataloader = EncodedTextDataloader(dataset, batch_size=16, shuffle=False, drop_last=False)

    
    logger.info("Generating batches:")


    logger.info("Iterating through dataloader:")
    for batch_num, (input_batch, target_batch) in enumerate(dataloader):
        logger.info("Batch %d:", batch_num + 1)
        logger.info("Input: %s", input_batch.shape)
        logger.info("Target: %s", target_batch.shape)
        logger.info("=" * 50)   