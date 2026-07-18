## Load the text file and return the content as a string
def load_text_file(file_path):
    """
    Load the content of a text file and return it as a string."""
    with open(file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    return content



if __name__ == "__main__":
    # Example usage
    file_path = "datasets/tinyshakes.txt"
    content = load_text_file(file_path)
    print(content)