"""
Byte Pair Encoding (BPE) Tokenizer Implementation

This module implements a BPE tokenizer that can learn subword units from a corpus
and encode/decode text using those learned units.
"""

import re
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Set
import json


class BPETokenizer:
    """
    A Byte Pair Encoding (BPE) tokenizer that learns subword units from text.
    
    BPE is a subword tokenization algorithm that iteratively merges the most
    frequent pair of consecutive bytes/subwords in a corpus.
    """
    
    def __init__(self, vocab_size: int = 1000, unk_token: str = "<UNK>"):
        """
        Initialize the BPE tokenizer.
        
        Args:
            vocab_size: Target vocabulary size (including special tokens)
            unk_token: Token to use for unknown words
        """
        self.vocab_size = vocab_size
        self.unk_token = unk_token
        self.word_freqs = defaultdict(int)
        self.vocab = {}
        self.merges = []
        self.bpe_ranks = {}
        
        # Special tokens
        self.special_tokens = {
            "<PAD>": 0,
            unk_token: 1,
            "<BOS>": 2,  # Beginning of sequence
            "<EOS>": 3,  # End of sequence
        }
        
    def _get_word_freqs(self, corpus: List[str]) -> None:
        """Extract word frequencies from corpus."""
        self.word_freqs = defaultdict(int)
        for text in corpus:
            # Split on whitespace and punctuation
            words = re.findall(r'\S+', text)
            for word in words:
                self.word_freqs[word] += 1
    
    def _get_stats(self, splits: Dict[str, List[str]]) -> Dict[Tuple[str, str], int]:
        """Get statistics of adjacent pairs in the splits."""
        pairs = defaultdict(int)
        for word, word_splits in splits.items():
            for i in range(len(word_splits) - 1):
                pair = (word_splits[i], word_splits[i + 1])
                pairs[pair] += self.word_freqs[word]
        return pairs
    
    def _get_splits(self, word: str) -> List[str]:
        """Split word into characters with end-of-word marker."""
        return list(word) + ['</w>']
    
    def _merge_pair(self, a: str, b: str, splits: Dict[str, List[str]]) -> None:
        """Merge pair (a, b) in all splits."""
        bigram = a + b
        new_splits = {}
        
        for word in splits:
            new_word = []
            i = 0
            word_splits = splits[word]
            
            while i < len(word_splits):
                if (i < len(word_splits) - 1 and 
                    word_splits[i] == a and word_splits[i + 1] == b):
                    new_word.append(bigram)
                    i += 2
                else:
                    new_word.append(word_splits[i])
                    i += 1
            new_splits[word] = new_word
        
        return new_splits
    
    def train(self, corpus: List[str]) -> None:
        """
        Train the BPE tokenizer on a corpus.
        
        Args:
            corpus: List of text strings to train on
        """
        # Step 1: Get word frequencies
        self._get_word_freqs(corpus)
        
        # Step 2: Initialize splits (each word as characters)
        splits = {
            word: self._get_splits(word) 
            for word in self.word_freqs.keys()
        }
        
        # Step 3: Build base vocabulary (all characters)
        vocab = set()
        for word_splits in splits.values():
            vocab.update(word_splits)
        
        # Build vocabulary with special tokens
        self.vocab = {tok: idx for idx, tok in enumerate(self.special_tokens.keys())}
        num_special = len(self.special_tokens)
        
        # Add base characters to vocabulary
        for char in sorted(vocab):
            if char not in self.vocab:
                self.vocab[char] = len(self.vocab)
        
        # Step 4: Iteratively merge most frequent pairs
        num_merges = self.vocab_size - len(self.vocab)
        self.merges = []
        self.bpe_ranks = {}
        
        for i in range(num_merges):
            pairs = self._get_stats(splits)
            
            if not pairs:
                break
            
            # Get most frequent pair
            best_pair = max(pairs, key=pairs.get)
            
            # Merge the pair
            splits = self._merge_pair(best_pair[0], best_pair[1], splits)
            
            # Update vocabulary
            new_token = best_pair[0] + best_pair[1]
            if new_token not in self.vocab:
                self.vocab[new_token] = len(self.vocab)
            
            # Record merge
            self.merges.append(best_pair)
            self.bpe_ranks[best_pair] = len(self.merges)
        
        print(f"Training completed. Learned {len(self.merges)} merges.")
        print(f"Final vocabulary size: {len(self.vocab)}")
    
    def _apply_bpe(self, word: str) -> List[str]:
        """
        Apply BPE encoding to a single word.
        
        Args:
            word: Word to encode
            
        Returns:
            List of BPE subword tokens
        """
        if word in self.vocab:
            return [word]
        
        # Get initial splits
        splits = self._get_splits(word)
        
        # Apply merges in order
        for pair in self.merges:
            new_splits = []
            i = 0
            while i < len(splits):
                if (i < len(splits) - 1 and 
                    splits[i] == pair[0] and splits[i + 1] == pair[1]):
                    new_splits.append(pair[0] + pair[1])
                    i += 2
                else:
                    new_splits.append(splits[i])
                    i += 1
            splits = new_splits
        
        return splits
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text into token IDs.
        
        Args:
            text: Input text string
            
        Returns:
            List of token IDs
        """
        # Split text into words
        words = re.findall(r'\S+', text)
        
        token_ids = []
        for word in words:
            bpe_tokens = self._apply_bpe(word)
            for token in bpe_tokens:
                if token in self.vocab:
                    token_ids.append(self.vocab[token])
                else:
                    token_ids.append(self.vocab[self.unk_token])
        
        return token_ids
    
    def encode_with_tokens(self, text: str) -> Tuple[List[int], List[str]]:
        """
        Encode text and return both token IDs and token strings.
        
        Args:
            text: Input text string
            
        Returns:
            Tuple of (token_ids, token_strings)
        """
        words = re.findall(r'\S+', text)
        
        token_ids = []
        token_strings = []
        
        for word in words:
            bpe_tokens = self._apply_bpe(word)
            for token in bpe_tokens:
                if token in self.vocab:
                    token_ids.append(self.vocab[token])
                    token_strings.append(token)
                else:
                    token_ids.append(self.vocab[self.unk_token])
                    token_strings.append(self.unk_token)
        
        return token_ids, token_strings
    
    def decode(self, token_ids: List[int]) -> str:
        """
        Decode token IDs back to text.
        
        Args:
            token_ids: List of token IDs
            
        Returns:
            Decoded text string
        """
        # Reverse vocabulary mapping
        id_to_token = {v: k for k, v in self.vocab.items()}
        
        tokens = []
        for token_id in token_ids:
            if token_id in id_to_token:
                token = id_to_token[token_id]
                # Skip special tokens (except we'll handle them in the text)
                if token not in self.special_tokens:
                    tokens.append(token)
                elif token == self.unk_token:
                    tokens.append(self.unk_token)
        
        # Join tokens and clean up end-of-word markers
        text = ''.join(tokens)
        # Replace </w> with space
        text = text.replace('</w>', ' ')
        # Clean up multiple spaces
        text = ' '.join(text.split())
        text = text.strip()
        
        return text
    
    def save(self, filepath: str) -> None:
        """Save the tokenizer to a JSON file."""
        data = {
            'vocab_size': self.vocab_size,
            'unk_token': self.unk_token,
            'vocab': self.vocab,
            'merges': [list(merge) for merge in self.merges],
            'special_tokens': self.special_tokens
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"Tokenizer saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load the tokenizer from a JSON file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.vocab_size = data['vocab_size']
        self.unk_token = data['unk_token']
        self.vocab = {k: int(v) for k, v in data['vocab'].items()}
        self.merges = [tuple(merge) for merge in data['merges']]
        self.special_tokens = data['special_tokens']
        
        # Rebuild bpe_ranks
        self.bpe_ranks = {tuple(merge): idx + 1 for idx, merge in enumerate(self.merges)}
        
        print(f"Tokenizer loaded from {filepath}")
    
    def get_vocab_size(self) -> int:
        """Get the current vocabulary size."""
        return len(self.vocab)
    
    def get_stats(self) -> Dict:
        """Get statistics about the tokenizer."""
        return {
            'vocab_size': len(self.vocab),
            'num_merges': len(self.merges),
            'special_tokens': list(self.special_tokens.keys())
        }

