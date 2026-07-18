class EncodeDecode:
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
    # Example usage
    text = "Hello, World!"
    encoder_decoder = EncodeDecode(text)
    
    encoded = encoder_decoder.encode(text)
    print("Encoded:", encoded)
    
    decoded = encoder_decoder.decode(encoded)
    print("Decoded:", decoded)