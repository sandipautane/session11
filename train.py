"""
Training script for BPE Tokenizer

This script demonstrates how to train a BPE tokenizer on a corpus.
"""

from bpe_tokenizer import BPETokenizer
import sys


def load_corpus(filepath: str) -> list:
    """Load corpus from a text file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        return [line.strip() for line in lines if line.strip()]
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        sys.exit(1)


def create_sample_corpus() -> list:
    """Create a sample corpus with Brahmi script for demonstration."""
    return [
        "𑀅𑀢𑁆𑀢𑀺 𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺 𑀢𑁆𑀬𑀸𑀫𑀳𑀭𑀸𑀚𑀸𑀓𑁆𑀱𑀺𑀢𑁆𑀭𑀬𑀸𑀲𑁆𑀰𑀭𑀓𑀸𑀭𑀸𑀡𑀺𑀅𑀝𑀬𑀸𑀢𑁆𑀢𑀺 𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺",
        "𑀓𑀸𑀭𑀸𑀡𑀺𑀅𑀝𑀬𑀸𑀢𑁆𑀢𑀺 𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺 𑀢𑁆𑀬𑀸𑀫𑀳𑀭𑀸𑀚𑀸𑀓𑁆𑀱𑀺𑀢𑁆𑀭𑀬𑀸𑀲𑁆𑀰𑀭𑀓𑀸𑀭𑀸𑀡𑀺𑀅𑀝𑀬𑀸𑀢𑁆𑀢𑀺 𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺",
        "𑀢𑁆𑀬𑀸𑀫𑀳𑀭𑀸𑀚𑀸𑀓𑁆𑀱𑀺𑀢𑁆𑀭𑀬𑀸𑀲𑁆𑀰𑀭𑀓𑀸𑀭𑀸𑀡𑀺𑀅𑀝𑀬𑀸𑀢𑁆𑀢𑀺 𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺 𑀢𑁆𑀬𑀸𑀫𑀳𑀭𑀸𑀚𑀸𑀓𑁆𑀱𑀺𑀢𑁆𑀭𑀬𑀸𑀲𑁆𑀰𑀭𑀓𑀸𑀭𑀸𑀡𑀺𑀅𑀝𑀬𑀸𑀢𑁆𑀢𑀺 𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺",
        "𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺 𑀢𑁆𑀬𑀸𑀫𑀳𑀭𑀸𑀚𑀸𑀓𑁆𑀱𑀺𑀢𑁆𑀭𑀬𑀸𑀲𑁆𑀰𑀭𑀓𑀸𑀭𑀸𑀡𑀺𑀅𑀝𑀬𑀸𑀢𑁆𑀢𑀺 𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺",
        "𑀧𑀼𑀝𑁆𑀞𑀁 𑀲𑀼𑀩𑀲𑀺𑀢𑁆𑀭𑀲𑁆𑀲𑀬𑀁 𑀥𑀁𑀫𑁆𑀫𑀬𑀁 𑀅𑀦𑀼𑀧𑀧𑁆𑀧𑀦𑀁",
        "𑀧𑀸𑀧𑀁 𑀅𑀓𑀸𑀭𑀁 𑀦𑀁 𑀘𑀁𑀤𑀸𑀦𑀁 𑀧𑀼𑀢𑁆𑀢𑀁 𑀥𑀁𑀢𑁆𑀢𑀁 𑀘𑀸𑀬𑀁 𑀑𑀤𑀺𑀢𑁆𑀢𑀁 𑀯𑀸𑀬𑀁 𑀧𑀬𑁄𑀢𑁆𑀢𑀁",
        "𑀅𑀦𑀺𑀘𑁆𑀘𑀸 𑀯𑀸𑀢𑀁 𑀲𑀁𑀓𑀸𑀭𑁄 𑀅𑀦𑀺𑀘𑁆𑀘𑀸 𑀳𑀺𑀢𑀸𑀧𑀺 𑀚𑀸𑀢𑀺𑀉𑀧𑀧𑁆𑀧𑀦𑁄",
        "𑀅𑀧𑁆𑀧𑀸𑀧𑀁 𑀚𑀸𑀢𑀺 𑀳𑀸𑀦𑀁 𑀅𑀧𑁆𑀧𑀸𑀧𑀁 𑀧𑀸𑀧𑀁 𑀅𑀧𑁆𑀧𑀸𑀧𑀁 𑀧𑀸𑀩𑀸𑀭𑀁 𑀧𑀸𑀧𑀁",
        "𑀦𑀸𑀳𑀁 𑀫𑀸𑀢𑀸 𑀅𑀧𑀺𑀢𑁆𑀢𑀸 𑀦𑀸𑀳𑀁 𑀧𑀺𑀢𑁆𑀢𑀸 𑀅𑀧𑀺𑀢𑁆𑀢𑀸",
        "𑀲𑀩𑁆𑀩𑀲𑁆𑀫𑀸𑀲𑀁𑀓𑀁𑀲𑁆𑀲𑀬𑀁 𑀧𑀼𑀢𑁆𑀢𑀁 𑀅𑀧𑀺𑀢𑁆𑀢𑀸 𑀧𑀸𑀧𑀁",
        "𑀦𑀸𑀳𑀁 𑀚𑀸𑀢𑀺 𑀅𑀧𑀺𑀢𑁆𑀢𑀸 𑀦𑀸𑀳𑀁 𑀧𑀸𑀧𑀁 𑀅𑀧𑀺𑀢𑁆𑀢𑀸 𑀧𑀸𑀧𑀁",
        "𑀧𑀁𑀦𑀸𑀑𑀧𑀁𑀢𑀁 𑀧𑀸𑀧𑀁 𑀅𑀧𑀺𑀢𑁆𑀢𑀸 𑀧𑀸𑀧𑀁",
        "𑀫𑀦𑁄𑀧𑀼𑀩𑁆𑀩𑀁 𑀥𑀫𑁆𑀫𑀁 𑀫𑀦𑁄𑀐𑀁 𑀥𑀫𑁆𑀫𑀁 𑀫𑀦𑁄𑀯𑀸 𑀥𑀫𑁆𑀫𑀁",
        "𑀫𑀦𑁄 𑀅𑀭𑀺𑀧𑁆𑀯𑀁 𑀥𑀫𑁆𑀫𑀁 𑀫𑀦𑁄 𑀫𑀸𑀦𑀁 𑀥𑀫𑁆𑀫𑀁",
        "𑀥𑀫𑁆𑀫𑀁 𑀫𑀦𑁄𑀧𑀼𑀩𑁆𑀩𑀁 𑀯𑀸𑀭𑀁 𑀥𑀫𑁆𑀫𑀁 𑀫𑀦𑁄𑀳𑀁",
        "𑀯𑀸𑀭𑀁 𑀫𑀁𑀦𑀸𑀢𑀁 𑀥𑀫𑁆𑀫𑀁 𑀫𑀦𑁄𑀳𑀁 𑀯𑀸𑀭𑀁",
        "𑀫𑀁𑀦𑀸 𑀥𑀫𑁆𑀫𑀁 𑀯𑀸𑀳𑀺 𑀫𑀁𑀦𑀸 𑀲𑀸𑀢𑀁 𑀯𑀸𑀳𑀺",
        "𑀫𑀁𑀦𑀸 𑀲𑀸𑀢𑀁 𑀯𑀸𑀳𑀺 𑀫𑀁𑀦𑀸 𑀭𑀸𑀚𑀁 𑀯𑀸𑀳𑀺",
        "𑀤𑀁𑀫𑁆𑀫𑀁 𑀫𑀁 𑀅𑀢𑀁 𑀯𑀸𑀳𑀺 𑀤𑀁𑀫𑁆𑀫𑀁 𑀫𑀁 𑀧𑀁𑀦𑀸 𑀯𑀸𑀳𑀺",
        "𑀤𑀁𑀫𑁆𑀫𑀁 𑀫𑀁 𑀫𑀁𑀢𑀁 𑀯𑀸𑀳𑀺 𑀤𑀁𑀫𑁆𑀫𑀁 𑀫𑀁 𑀓𑀸𑀭𑀁 𑀯𑀸𑀳𑀺",
    ]


def main():
    """Main training function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train a BPE tokenizer')
    parser.add_argument(
        '--corpus',
        type=str,
        default=None,
        help='Path to training corpus file (one sentence per line)'
    )
    parser.add_argument(
        '--vocab-size',
        type=int,
        default=1000,
        help='Target vocabulary size (default: 1000)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='bpe_tokenizer.json',
        help='Output path for saved tokenizer (default: bpe_tokenizer.json)'
    )
    parser.add_argument(
        '--use-sample',
        action='store_true',
        help='Use sample corpus instead of a file'
    )
    
    args = parser.parse_args()
    
    # Load corpus
    if args.use_sample or args.corpus is None:
        print("Using sample corpus...")
        corpus = create_sample_corpus()
    else:
        print(f"Loading corpus from {args.corpus}...")
        corpus = load_corpus(args.corpus)
    
    print(f"Loaded {len(corpus)} sentences.")
    
    # Initialize tokenizer
    print(f"\nInitializing BPE tokenizer with vocab_size={args.vocab_size}...")
    tokenizer = BPETokenizer(vocab_size=args.vocab_size)
    
    # Train tokenizer
    print("\nTraining tokenizer...")
    tokenizer.train(corpus)
    
    # Save tokenizer
    print(f"\nSaving tokenizer to {args.output}...")
    tokenizer.save(args.output)
    
    # Display statistics
    print("\n" + "="*50)
    print("Tokenizer Statistics:")
    print("="*50)
    stats = tokenizer.get_stats()
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Show some example encodings
    print("\n" + "="*50)
    print("Example Encodings:")
    print("="*50)
    
    test_sentences = [
        "𑀅𑀢𑁆𑀢𑀺 𑀳𑀺 𑀧𑀼𑀭𑀸𑀯𑀸𑀤𑀺",
        "𑀧𑀼𑀝𑁆𑀞𑀁 𑀲𑀼𑀩𑀲𑀺𑀢𑁆𑀭𑀲𑁆𑀲𑀬𑀁 𑀥𑀁𑀫𑁆𑀫𑀬𑀁",
        "𑀫𑀦𑁄𑀧𑀼𑀩𑁆𑀩𑀁 𑀥𑀫𑁆𑀫𑀁 𑀫𑀦𑁄𑀐𑀁"
    ]
    
    for sentence in test_sentences:
        token_ids, tokens = tokenizer.encode_with_tokens(sentence)
        decoded = tokenizer.decode(token_ids)
        
        print(f"\nOriginal: {sentence}")
        print(f"Tokens: {tokens}")
        print(f"Token IDs: {token_ids}")
        print(f"Decoded: {decoded}")


if __name__ == '__main__':
    main()

