from transformers import BertTokenizer
import os

MODEL_NAME = "bert-base-uncased"
SAVE_PATH = "../bert_local"

if not os.path.exists(SAVE_PATH):
    print(f"Downloading and saving tokenizer for '{MODEL_NAME}' to '{SAVE_PATH}'")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.save_pretrained(SAVE_PATH)
    print("Download complete.")
else:
    print(f"Tokenizer already exists at '{SAVE_PATH}'")
