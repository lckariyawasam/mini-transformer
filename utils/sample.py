import logging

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


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    # Example usage of batch_sample
    # sample_data = list(range(38))
    sample_data = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum."
    batch_size = 8

    logger.info("Generating batches:")
    for batch_num, (input_batch, target_batch) in enumerate(batch_sample(sample_data, batch_size)):
        logger.info("Batch %d:", batch_num + 1)
        logger.info("Input: %s", input_batch)
        logger.info("Target: %s", target_batch)
        logger.info("=" * 50)