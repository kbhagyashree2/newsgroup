import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
import math
import re
from collections import Counter
import pickle

class SimpleTokenizer:
    """Basic tokenizer for text processing"""
    def __init__(self):
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.vocab_size = 0
    
    def build_vocab(self, texts, min_freq=2):
        """Build vocabulary from texts"""
        # Simple word tokenization
        all_words = []
        for text in texts:
            words = re.findall(r'\b\w+\b|[.!?]', text.lower())
            all_words.extend(words)
        
        # Count frequencies
        word_freq = Counter(all_words)
        
        # Add special tokens
        self.word_to_idx = {'<PAD>': 0, '<UNK>': 1, '<START>': 2, '<END>': 3}
        idx = 4
        
        # Add words above minimum frequency
        for word, freq in word_freq.items():
            if freq >= min_freq:
                self.word_to_idx[word] = idx
                idx += 1
        
        # Create reverse mapping
        self.idx_to_word = {v: k for k, v in self.word_to_idx.items()}
        self.vocab_size = len(self.word_to_idx)
        print(f"Vocabulary size: {self.vocab_size}")
    
    def encode(self, text, max_len=None):
        """Convert text to token indices"""
        words = re.findall(r'\b\w+\b|[.!?]', text.lower())
        indices = [self.word_to_idx.get(word, 1) for word in words]  # 1 is <UNK>
        
        if max_len:
            if len(indices) < max_len:
                indices.extend([0] * (max_len - len(indices)))  # Pad with <PAD>
            else:
                indices = indices[:max_len]
        
        return indices
    
    def decode(self, indices):
        """Convert token indices back to text"""
        words = [self.idx_to_word.get(idx, '<UNK>') for idx in indices if idx != 0]
        return ' '.join(words)

class TextDataset(Dataset):
    """Dataset class for text data"""
    def __init__(self, texts, tokenizer, seq_len=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.seq_len = seq_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        tokens = self.tokenizer.encode(text, max_len=self.seq_len)
        
        # For language modeling, input is tokens[:-1], target is tokens[1:]
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        target_ids = torch.tensor(tokens[1:], dtype=torch.long)
        
        return input_ids, target_ids

class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism"""
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.size()
        
        # Generate Q, K, V
        Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply causal mask (for autoregressive generation)
        if mask is not None:
            scores.masked_fill_(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, V)
        
        # Reshape and project
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )
        
        return self.w_o(attention_output)

class TransformerBlock(nn.Module):
    """Single transformer block"""
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_output = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x

class SimpleLLM(nn.Module):
    """Simple Large Language Model"""
    def __init__(self, vocab_size, d_model=256, n_heads=8, n_layers=6, d_ff=1024, max_seq_len=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        # Output layer
        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        
    def create_causal_mask(self, seq_len):
        """Create causal mask for autoregressive generation"""
        mask = torch.tril(torch.ones(seq_len, seq_len))
        return mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dimensions
    
    def forward(self, x):
        batch_size, seq_len = x.size()
        
        # Create position indices
        positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
        
        # Embeddings
        token_emb = self.token_embedding(x)
        pos_emb = self.position_embedding(positions)
        x = self.dropout(token_emb + pos_emb)
        
        # Create causal mask
        mask = self.create_causal_mask(seq_len).to(x.device)
        
        # Apply transformer blocks
        for transformer in self.transformer_blocks:
            x = transformer(x, mask)
        
        # Final normalization and output projection
        x = self.norm(x)
        logits = self.output(x)
        
        return logits

def train_model(model, dataloader, tokenizer, epochs=10, lr=1e-4, device='cpu'):
    """Training function"""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding tokens
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (input_ids, target_ids) in enumerate(dataloader):
            input_ids, target_ids = input_ids.to(device), target_ids.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            logits = model(input_ids)
            
            # Calculate loss
            loss = criterion(logits.reshape(-1, tokenizer.vocab_size), target_ids.reshape(-1))
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 50 == 0:
                print(f'Epoch {epoch+1}/{epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}')
        
        avg_loss = total_loss / len(dataloader)
        print(f'Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}')

def generate_text(model, tokenizer, prompt, max_length=50, temperature=0.8, device='cpu'):
    """Generate text using the trained model"""
    model.eval()
    
    # Encode prompt
    tokens = tokenizer.encode(prompt)
    tokens = torch.tensor([tokens], dtype=torch.long).to(device)
    
    with torch.no_grad():
        for _ in range(max_length):
            # Get model predictions
            logits = model(tokens)
            next_token_logits = logits[0, -1, :] / temperature
            
            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            
            # Add to sequence
            tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=1)
            
            # Stop at max sequence length
            if tokens.size(1) >= model.max_seq_len:
                break
    
    # Decode generated text
    generated_tokens = tokens[0].cpu().numpy()
    return tokenizer.decode(generated_tokens)

def find_relevant_context(query, texts, top_k=3):
    """Find most relevant texts for the query using simple keyword matching"""
    query_words = set(re.findall(r'\b\w+\b', query.lower()))
    
    scores = []
    for i, text in enumerate(texts):
        text_words = set(re.findall(r'\b\w+\b', str(text).lower()))
        # Simple overlap score
        overlap = len(query_words.intersection(text_words))
        scores.append((overlap, i, text))
    
    # Sort by score and return top_k
    scores.sort(reverse=True, key=lambda x: x[0])
    return [text for _, _, text in scores[:top_k] if scores[0][0] > 0]

def answer_question(model, tokenizer, query, texts, device='cpu', max_length=100):
    """Answer a question using the trained model and relevant context"""
    # Find relevant context
    relevant_texts = find_relevant_context(query, texts, top_k=2)
    
    if not relevant_texts:
        return "I couldn't find relevant information to answer your question."
    
    # Create a prompt with context and question
    context = " ".join(relevant_texts[:2])[:200]  # Limit context length
    prompt = f"Context: {context}\nQuestion: {query}\nAnswer:"
    
    # Generate answer
    answer = generate_text(model, tokenizer, prompt, max_length=max_length, temperature=0.7, device=device)
    
    # Extract just the answer part (after "Answer:")
    if "answer:" in answer.lower():
        answer_part = answer.lower().split("answer:")[-1].strip()
        return answer_part
    
    return answer

def load_trained_model(model_path='simple_llm.pth', tokenizer_path='tokenizer.pkl', device='cpu'):
    """Load a previously trained model and tokenizer"""
    try:
        # Load tokenizer
        with open(tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)
        
        # Initialize model with same parameters
        model = SimpleLLM(
            vocab_size=tokenizer.vocab_size,
            d_model=256,
            n_heads=8,
            n_layers=8,
            d_ff=1024,
            max_seq_len=128,
            dropout=0.1
        )
        
        # Load model weights
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        
        return model, tokenizer
    except FileNotFoundError as e:
        print(f"Model files not found: {e}")
        print("Please train the model first by running the training section.")
        return None, None

def interactive_qa_session():
    """Interactive Q&A session with the trained model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load trained model
    print("Loading trained model...")
    model, tokenizer = load_trained_model(device=device)
    
    if model is None or tokenizer is None:
        return
    
    # Load the original texts for context
    print("Loading text data for context...")
    df = pd.read_csv('talk.politics.mideast.csv')
    texts = df['body'].dropna().tolist()
    
    print(f"Loaded model and {len(texts)} text samples for context.")
    print("\n" + "="*50)
    print("QUESTION ANSWERING SYSTEM")
    print("="*50)
    print("Ask questions about the Middle East political discussions.")
    print("Type 'quit' or 'exit' to end the session.")
    print("Type 'train' to retrain the model.")
    print("-"*50)
    
    while True:
        try:
            query = input("\nYour question: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if query.lower() == 'train':
                print("Starting training process...")
                train_new_model()
                # Reload the model after training
                model, tokenizer = load_trained_model(device=device)
                continue
            
            if not query:
                print("Please enter a question.")
                continue
            
            print("\nThinking...")
            answer = answer_question(model, tokenizer, query, texts, device=device)
            print(f"\nAnswer: {answer}")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

def train_new_model():
    """Train a new model (extracted from main function)"""
    # Load your CSV data
    print("Loading CSV data...")
    df = pd.read_csv('talk.politics.mideast.csv')
    
    # Using the 'body' column which contains the text content
    texts = df['body'].dropna().tolist()
    
    print(f"Loaded {len(texts)} text samples")
    
    # Initialize tokenizer and build vocabulary
    print("Building vocabulary...")
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(texts, min_freq=2)
    
    # Create dataset and dataloader
    seq_len = 128
    dataset = TextDataset(texts, tokenizer, seq_len=seq_len)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Initialize model
    print("Initializing model...")
    model = SimpleLLM(
        vocab_size=tokenizer.vocab_size,
        d_model=256,
        n_heads=8,
        n_layers=8,
        d_ff=1024,
        max_seq_len=seq_len,
        dropout=0.1
    )
    
    # Check if CUDA is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Train the model
    print("Starting training...")
    train_model(model, dataloader, tokenizer, epochs=20, lr=5e-4, device=device)
    
    # Save model and tokenizer
    torch.save(model.state_dict(), 'simple_llm.pth')
    with open('tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    
    print("Training completed! Model saved as 'simple_llm.pth'")

# Main script
def main():
    import os
    
    print("="*60)
    print("SIMPLE QUESTION ANSWERING SYSTEM")
    print("="*60)
    print("1. Train new model")
    print("2. Start Q&A session (requires trained model)")
    print("3. Exit")
    print("-"*60)
    
    while True:
        choice = input("Choose an option (1-3): ").strip()
        
        if choice == '1':
            print("\nStarting model training...")
            train_new_model()
            print("\nTraining completed! You can now use option 2 for Q&A.")
            
        elif choice == '2':
            if os.path.exists('simple_llm.pth') and os.path.exists('tokenizer.pkl'):
                interactive_qa_session()
            else:
                print("\nNo trained model found. Please train a model first (option 1).")
                
        elif choice == '3':
            print("Goodbye!")
            break
            
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()