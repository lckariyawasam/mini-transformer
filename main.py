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


    for x,y in batch_sample(text_data, batch_size=128):
        print("Input:", x)
        print("Target:", y)
        print("="*50)
    
        # Example encoding and decoding
        encoded = encoder_decoder.encode(x)
        print("Encoded:", "="*40)
        print(encoded)
        print("="*50)
        
        decoded = encoder_decoder.decode(encoded)

        print("Decoded:", "="*40)
        print(decoded)
        print("="*50)