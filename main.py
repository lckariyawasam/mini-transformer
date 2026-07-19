import logging

from utils import *

DATA_PATH = "data/tinyshakes.txt"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    # Load the text data
    text_data = load_text_file(DATA_PATH)
    logger.info("Loaded text data:")
    logger.info(text_data[:100])  # Log the first 100 characters of the loaded text

    # Initialize the encoder/decoder with the loaded text
    encoder_decoder = EncodeDecode(text_data)

    logger.info("Vocabulary size: %s", encoder_decoder.get_vocab_size())
    logger.info("=" * 50)


    for x,y in batch_sample(text_data, batch_size=128):
        logger.info("Input: %s", x)
        logger.info("Target: %s", y)
        logger.info("=" * 50)

        # Example encoding and decoding
        encoded = encoder_decoder.encode(x)
        logger.info("Encoded: %s", "=" * 40)
        logger.info(encoded)
        logger.info("=" * 50)

        decoded = encoder_decoder.decode(encoded)

        logger.info("Decoded: %s", "=" * 40)
        logger.info(decoded)
        logger.info("=" * 50)