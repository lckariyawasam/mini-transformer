from utils import *

DATA_PATH = "data/tinyshakes.txt"

if __name__ == "__main__":
    # Load the text data
    text_data = load_text_file(DATA_PATH)
    print("Loaded text data:")
    print(text_data[:100])  # Print the first 100 characters of the loaded text

    # Initialize the encoder/decoder with the loaded text
    encoder_decoder = EncodeDecode(text_data)

    print("Vocabulary size:", encoder_decoder.get_vocab_size())
    print("="*50)
    
    # Example encoding and decoding
    encoded = encoder_decoder.encode(text_data[:100])  # Encode the first 50 characters
    print("Encoded:", "="*40)
    print(encoded)
    print("="*50)
    
    decoded = encoder_decoder.decode(encoded)

    print("Decoded:", "="*40)
    print(decoded)
    print("="*50)