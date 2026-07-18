def train_test_split(data, test_size=0.1):
    """
    Splits the given data into training and testing sets.

    Parameters:
    - data: The data to be split (list or array-like).
    - test_size: The proportion of the dataset to include in the test split (default is 0.1).

    Returns:
    - train_data: The training data.
    - test_data: The testing data.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    # Calculate the number of test samples
    num_test_samples = int(len(data) * test_size)

    # Split the data
    test_data = data[:num_test_samples]
    train_data = data[num_test_samples:]

    return train_data, test_data