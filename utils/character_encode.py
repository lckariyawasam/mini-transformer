import logging

logger = logging.getLogger(__name__)


class CharacterEncoder:
    def __init__(self, text):
        characters = sorted(set(text))
        self.encoder = {char: idx for idx, char in enumerate(characters)}
        self.decoder = {idx: char for idx, char in enumerate(characters)}

    def get_vocab_size(self):
        return len(self.encoder)

    def encode(self, text):
        return [self.encoder[char] for char in text]
    
    def decode(self, indices):
        return ''.join(self.decoder[idx] for idx in indices)
    


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    # Example usage
    text = "Hello, World!"
    encoder_decoder = CharacterEncoder(text)

    encoded = encoder_decoder.encode(text)
    logger.info("Encoded: %s", encoded)

    decoded = encoder_decoder.decode(encoded)
    logger.info("Decoded: %s", decoded)