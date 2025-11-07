"""
Simple example demonstrating BPE tokenizer usage.
"""

from bpe_tokenizer import BPETokenizer


def main():
    # Create sample corpus
    corpus = [
        "Hello world",
        "This is a test",
        "Tokenization is important",
        "BPE is a subword tokenization method",
        "Machine learning models use tokenizers",
    ]
    
    print("="*60)
    print("BPE Tokenizer Example")
    print("="*60)
    
    # Initialize and train tokenizer
    print("\n1. Initializing tokenizer...")
    tokenizer = BPETokenizer(vocab_size=500)
    
    print("\n2. Training on corpus...")
    tokenizer.train(corpus)
    
    # Show statistics
    print("\n3. Tokenizer Statistics:")
    stats = tokenizer.get_stats()
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    # Test encoding
    print("\n4. Testing encoding:")
    test_texts = [
        "Hello world",
        "This is a new sentence",
        "Unknown word: xyzabc123"
    ]
    
    for text in test_texts:
        print(f"\n   Text: '{text}'")
        token_ids, tokens = tokenizer.encode_with_tokens(text)
        decoded = tokenizer.decode(token_ids)
        
        print(f"   Tokens: {tokens}")
        print(f"   Token IDs: {token_ids}")
        print(f"   Decoded: '{decoded}'")
    
    # Save tokenizer
    print("\n5. Saving tokenizer...")
    tokenizer.save("example_tokenizer.json")
    
    # Load and test
    print("\n6. Loading tokenizer and testing...")
    new_tokenizer = BPETokenizer()
    new_tokenizer.load("example_tokenizer.json")
    
    test_text = "Machine learning is fascinating"
    token_ids, tokens = new_tokenizer.encode_with_tokens(test_text)
    print(f"   Text: '{test_text}'")
    print(f"   Tokens: {tokens}")
    
    print("\n" + "="*60)
    print("Example completed successfully!")
    print("="*60)


if __name__ == '__main__':
    main()

