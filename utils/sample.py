def batch_sample(data, batch_size=256):
    """
    Generates batches of data for training.
    Each batch consists of a sequence of input data and the corresponding target data (next token in the sequence).
    """
    for i in range(0, len(data) - 1, batch_size):
        x = data[i:i + batch_size]
        y = data[i + 1:i + batch_size + 1]
        if len(x) < batch_size:
            ## Pad the last batch if it's smaller than the batch size
            x = x + " " * (batch_size - len(x))  # Assuming 0 is the padding token
            y = y + " " * (batch_size - len(y))  # Assuming 0 is the padding token
        yield x, y


if __name__ == "__main__":
    # Example usage of batch_sample
    # sample_data = list(range(38))
    sample_data = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum."
    batch_size = 8

    print("Generating batches:")
    for batch_num, (input_batch, target_batch) in enumerate(batch_sample(sample_data, batch_size)):
        print(f"Batch {batch_num + 1}:")
        print("Input:", input_batch)
        print("Target:", target_batch)
        print("="*50)