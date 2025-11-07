"""
Demo script for BPE Tokenizer

This script demonstrates how to use a trained BPE tokenizer.
"""

from bpe_tokenizer import BPETokenizer
import sys


def main():
    """Main demo function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Demo BPE tokenizer usage')
    parser.add_argument(
        '--model',
        type=str,
        default='bpe_tokenizer.json',
        help='Path to saved tokenizer model (default: bpe_tokenizer.json)'
    )
    parser.add_argument(
        '--text',
        type=str,
        default=None,
        help='Text to encode (if not provided, uses interactive mode)'
    )
    
    args = parser.parse_args()
    
    # Load tokenizer
    print(f"Loading tokenizer from {args.model}...")
    try:
        tokenizer = BPETokenizer()
        tokenizer.load(args.model)
    except FileNotFoundError:
        print(f"Error: Model file '{args.model}' not found.")
        print("Please train a tokenizer first using train.py")
        sys.exit(1)
    
    # Display tokenizer info
    print("\n" + "="*50)
    print("Tokenizer Information:")
    print("="*50)
    stats = tokenizer.get_stats()
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Interactive mode
    if args.text:
        text = args.text
    else:
        print("\n" + "="*50)
        print("Interactive Mode (type 'quit' to exit)")
        print("="*50)
        print("\nEnter text to tokenize:")
    
    while True:
        if args.text:
            # One-time encoding
            text_to_encode = args.text
            args.text = None  # Clear for next iteration
        else:
            text_to_encode = input("\n> ").strip()
            if not text_to_encode or text_to_encode.lower() == 'quit':
                break
        
        if not text_to_encode:
            continue
        
        # Encode
        token_ids, tokens = tokenizer.encode_with_tokens(text_to_encode)
        
        # Decode
        decoded = tokenizer.decode(token_ids)
        
        # Display results
        print("\n" + "-"*50)
        print(f"Original text: {text_to_encode}")
        print(f"Number of tokens: {len(token_ids)}")
        print(f"Tokens: {tokens}")
        print(f"Token IDs: {token_ids}")
        print(f"Decoded text: {decoded}")
        print("-"*50)
        
        if args.text is None:
            continue
        else:
            break
    
    print("\nGoodbye!")


if __name__ == '__main__':
    main()

