# BPE Tokenizer Project

A pure Python implementation of Byte Pair Encoding (BPE) tokenizer for natural language processing, with support for Brahmi script and Pali texts.

## Overview

Byte Pair Encoding (BPE) is a subword tokenization algorithm that iteratively merges the most frequent pairs of consecutive bytes/subwords in a corpus. This implementation provides:

- **Training**: Learn BPE merges from a text corpus
- **Encoding**: Convert text to token IDs
- **Decoding**: Convert token IDs back to text
- **Serialization**: Save and load trained tokenizers

## Features

- Pure Python implementation (no external dependencies required)
- Configurable vocabulary size
- Support for special tokens (`<UNK>`, `<PAD>`, `<BOS>`, `<EOS>`)
- Save/load tokenizer models
- Interactive and batch processing modes

## Installation

This project uses only Python standard library, so no installation is required. Just ensure you have Python 3.7 or higher.

```bash
# Optional: Create a virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

## Quick Start

### 1. Train a Tokenizer

Train a tokenizer using the built-in Brahmi script sample corpus:

```bash
python train.py --use-sample --vocab-size 1000 --output brahmi_tokenizer.json
```

Or train on your own corpus file (supports any Unicode text including Brahmi script):

```bash
python train.py --corpus brahmi_sample.txt --vocab-size 2000 --output my_tokenizer.json
```

Or train on the included Brahmi script corpus:

```bash
python train.py --corpus brahmi_sample.txt --vocab-size 1000 --output brahmi_tokenizer.json
```

### 2. Use the Tokenizer

Interactive mode:

```bash
python demo.py --model brahmi_tokenizer.json
```

Batch mode with Brahmi script:

```bash
python demo.py --model brahmi_tokenizer.json --text "𑀅𑀢𑁆𑀢𑀺 𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺"
```

### 3. Run Example

See a complete example:

```bash
python example.py
```

## Usage in Python Code

```python
from bpe_tokenizer import BPETokenizer

# Initialize tokenizer
tokenizer = BPETokenizer(vocab_size=1000)

# Train on corpus (Brahmi script Pali verses)
corpus = [
    "𑀅𑀢𑁆𑀢𑀺 𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺",
    "𑀧𑀼𑀝𑁆𑀞𑀁 𑀲𑀼𑀩𑀲𑀺𑀢𑁆𑀭𑀲𑁆𑀲𑀬𑀁 𑀥𑀁𑀫𑁆𑀫𑀬𑀁",
    "𑀫𑀦𑁄𑀧𑀼𑀩𑁆𑀩𑀁 𑀥𑀫𑁆𑀫𑀁 𑀫𑀦𑁄𑀐𑀁"
]
tokenizer.train(corpus)

# Encode text
text = "𑀅𑀢𑁆𑀢𑀺 𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺"
token_ids, tokens = tokenizer.encode_with_tokens(text)
print(f"Tokens: {tokens}")
print(f"Token IDs: {token_ids}")

# Decode tokens
decoded = tokenizer.decode(token_ids)
print(f"Decoded: {decoded}")

# Save tokenizer
tokenizer.save("brahmi_tokenizer.json")

# Load tokenizer
new_tokenizer = BPETokenizer()
new_tokenizer.load("brahmi_tokenizer.json")
```

## Command Line Options

### train.py

- `--corpus`: Path to training corpus file (one sentence per line)
- `--vocab-size`: Target vocabulary size (default: 1000)
- `--output`: Output path for saved tokenizer (default: bpe_tokenizer.json)
- `--use-sample`: Use built-in sample corpus

### demo.py

- `--model`: Path to saved tokenizer model (default: bpe_tokenizer.json)
- `--text`: Text to encode (if not provided, uses interactive mode)

## How BPE Works

1. **Initialization**: Start with base vocabulary (all characters in corpus)
2. **Frequency Counting**: Count frequency of all adjacent character pairs
3. **Merging**: Iteratively merge the most frequent pair
4. **Repetition**: Repeat until desired vocabulary size is reached

The algorithm learns common subword units like:
- Character-level: `𑀅`, `𑀢`, `𑁆`, `𑀢`, `𑀺`
- Subword units: `𑀅𑀢𑁆`, `𑀢𑀺`, `</w>`, `𑀧𑀼`, `𑀭𑀸`
- Higher-level units: `𑀅𑀢𑁆𑀢𑀺</w>`, `𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺</w>`

## Project Structure

```
session11/
├── bpe_tokenizer.py    # Core BPE tokenizer implementation
├── train.py            # Training script (includes Brahmi script sample corpus)
├── demo.py             # Demo/interactive script
├── example.py          # Simple example script
├── brahmi_sample.txt   # Sample corpus with Brahmi script Pali verses
├── requirements.txt    # Dependencies (minimal)
└── README.md           # This file
```

## Brahmi Script Support

This project includes support for Brahmi script, an ancient Indian script used for writing Pali and other languages. The default sample corpus contains Pali verses in Brahmi script from Buddhist texts like the Dhammapada.

### Working with Brahmi Script

The tokenizer handles Unicode characters including Brahmi script (Unicode range: U+11000–U+1107F). You can:

1. Train on Brahmi script texts:
   ```bash
   python train.py --corpus brahmi_sample.txt --vocab-size 1000
   ```

2. Encode/decode Brahmi script text:
   ```python
   text = "𑀅𑀢𑁆𑀢𑀺 𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺"
   token_ids = tokenizer.encode(text)
   decoded = tokenizer.decode(token_ids)
   ```

## Special Tokens

- `<UNK>`: Unknown token (for out-of-vocabulary words)
- `<PAD>`: Padding token
- `<BOS>`: Beginning of sequence
- `<EOS>`: End of sequence

## Features for Brahmi Script

- **Brahmi Script Support**: Full Unicode support for Brahmi script characters
- **Pali Verse Corpus**: Included sample corpus with authentic Pali verses
- **Subword Tokenization**: Learns subword units specific to Brahmi script patterns
- **No External Dependencies**: Works with standard Python libraries only

## Limitations

- This is a basic implementation for educational purposes
- For production use, consider using established libraries like:
  - `tokenizers` (Hugging Face)
  - `sentencepiece` (Google)
  - `bpe` (Subword Neural Machine Translation)
- The sample corpus is limited in size; for production applications, use larger corpora

## License

This project is provided as-is for educational purposes.

## References

- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) - Original BPE paper
- [Brahmi Script](https://en.wikipedia.org/wiki/Brahmi_script) - Information about Brahmi script
- [Pali Language](https://en.wikipedia.org/wiki/Pali) - Information about Pali language

