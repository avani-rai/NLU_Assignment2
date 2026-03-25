import re

# Load raw text
with open("rawtext.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Convert to lowercase
text = text.lower()

# Remove punctuation and non-letter characters
text = re.sub(r'[^a-z\s]', ' ', text)

# Split into sentences (basic split)
sentences = text.split('.')

processed_sentences = []
all_tokens = []

for sentence in sentences:
    words = sentence.split()  # tokenize by spaces
    words = [w for w in words if len(w) > 2]  # remove short words
    
    if words:
        processed_sentences.append(words)
        all_tokens.extend(words)

# Save cleaned corpus
with open("cleaned_corpus.txt", "w", encoding="utf-8") as file:
    for sentence in processed_sentences:
        file.write(" ".join(sentence) + "\n")

# Dataset statistics
total_tokens = len(all_tokens)
vocab_size = len(set(all_tokens))

print("Total tokens:", total_tokens)
print("Vocabulary size:", vocab_size)

#code to get most frequent words:
from collections import Counter

# Count word frequencies
word_freq = Counter(all_tokens)

# Get top 20 most frequent words
top_words = word_freq.most_common(20)

print("\nTop 20 frequent words:\n")
for word, freq in top_words:
    print(f"{word}: {freq}")
