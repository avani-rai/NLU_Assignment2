import numpy as np
import random

# ---------------- LOAD DATA ----------------
sentences = []
with open("cleaned_corpus.txt") as f:
    for line in f:
        words = line.strip().split()
        if words:
            sentences.append(words)

# ---------------- BUILD VOCAB ----------------
words = list(set(word for sent in sentences for word in sent))
word2idx = {w: i for i, w in enumerate(words)}
idx2word = {i: w for w, i in word2idx.items()}

vocab_size = len(words)

print("Vocabulary size:", vocab_size)

# ---------------- SKIP-GRAM WITH NEGATIVE SAMPLING ----------------
def train_skipgram(embedding_dim=50, window=2, negative=2, epochs=3, lr=0.01):

    W1 = np.random.rand(vocab_size, embedding_dim)
    W2 = np.random.rand(embedding_dim, vocab_size)

    for epoch in range(epochs):
        loss = 0

        for sentence in sentences:
            for i, word in enumerate(sentence):
                target = word2idx[word]

                context = sentence[max(0, i-window):i] + sentence[i+1:i+window+1]

                for ctx_word in context:
                    ctx = word2idx[ctx_word]

                    # Positive sample
                    score = np.dot(W1[target], W2[:, ctx])
                    pred = 1 / (1 + np.exp(-score))
                    error = pred - 1

                    W1[target] -= lr * error * W2[:, ctx]
                    W2[:, ctx] -= lr * error * W1[target]

                    loss += -np.log(pred + 1e-9)

                    # Negative sampling
                    for _ in range(negative):
                        neg_word = random.randint(0, vocab_size-1)

                        score = np.dot(W1[target], W2[:, neg_word])
                        pred = 1 / (1 + np.exp(-score))
                        error = pred

                        W1[target] -= lr * error * W2[:, neg_word]
                        W2[:, neg_word] -= lr * error * W1[target]

                        loss += -np.log(1 - pred + 1e-9)

        print(f"Skip-gram Epoch {epoch+1}, Loss: {loss:.2f}")

    return W1

# ---------------- CBOW ----------------
def train_cbow(embedding_dim=50, window=2, epochs=3, lr=0.01):

    W1 = np.random.rand(vocab_size, embedding_dim)
    W2 = np.random.rand(embedding_dim, vocab_size)

    for epoch in range(epochs):
        loss = 0

        for sentence in sentences:
            for i, word in enumerate(sentence):

                context = sentence[max(0, i-window):i] + sentence[i+1:i+window+1]
                if not context:
                    continue

                context_idx = [word2idx[w] for w in context]
                target = word2idx[word]

                # Average context vectors
                h = np.mean(W1[context_idx], axis=0)

                # Softmax
                scores = np.dot(h, W2)
                exp_scores = np.exp(scores)
                probs = exp_scores / np.sum(exp_scores)

                loss += -np.log(probs[target] + 1e-9)

                # Gradient
                error = probs
                error[target] -= 1

                # Update
                W2 -= lr * np.outer(h, error)

                for idx in context_idx:
                    W1[idx] -= lr * np.dot(W2, error) / len(context_idx)

        print(f"CBOW Epoch {epoch+1}, Loss: {loss:.2f}")

    return W1

# ---------------- EXPERIMENTS ----------------
print("\n--- Running Experiments ---")

# Experiment 1
print("\nExperiment 1 (small model)")
skip1 = train_skipgram(embedding_dim=50, window=2, negative=2)
#cbow1 = train_cbow(embedding_dim=50, window=2)

# Experiment 2
print("\nExperiment 2 (medium model)")
#skip2 = train_skipgram(embedding_dim=100, window=4, negative=5)
#cbow2 = train_cbow(embedding_dim=100, window=4)

# Experiment 3
print("\nExperiment 3 (larger model)")
#skip3 = train_skipgram(embedding_dim=150, window=6, negative=8)
#cbow3 = train_cbow(embedding_dim=150, window=6)

print("\nAll experiments completed!")






# Choose a word from your vocab

embeddings=skip1
word = "student"   # you can change this

if word in word2idx:
    vector = embeddings[word2idx[word]]
    
    # Convert to comma-separated format
    vector_str = ", ".join([str(round(v, 4)) for v in vector])
    
    print(f"{word} - {vector_str}")
else:
    print("Word not found in vocabulary")


#task3
import numpy as np

# Cosine similarity
def cosine(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)

# Nearest neighbors
def nearest(word, embeddings):
    if word not in word2idx:
        print(word, "not found\n")
        return

    idx = word2idx[word]
    sims = []

    for i in range(vocab_size):
        if i != idx:
            sim = cosine(embeddings[idx], embeddings[i])
            sims.append((idx2word[i], sim))

    sims.sort(key=lambda x: x[1], reverse=True)

    print("\nTop 5 words for:", word)
    for w, s in sims[:5]:
        print(w, round(s, 3))


# Analogy
def analogy(a, b, c, embeddings):
    if a not in word2idx or b not in word2idx or c not in word2idx:
        print("Word missing\n")
        return

    vec = embeddings[word2idx[b]] - embeddings[word2idx[a]] + embeddings[word2idx[c]]

    sims = []
    for i in range(vocab_size):
        sims.append((idx2word[i], cosine(vec, embeddings[i])))

    sims.sort(key=lambda x: x[1], reverse=True)

    print(f"\n{a} : {b} :: {c} : ?")
    for w, s in sims[:3]:
        print(w, round(s, 3))


# Use smallest model
embeddings = skip1  # or cbow1

# -------- Nearest neighbors --------
nearest("research", embeddings)
nearest("student", embeddings)
nearest("phd", embeddings)
nearest("exam", embeddings)

# -------- Analogies --------
analogy("ug", "btech", "pg", embeddings)
analogy("student", "exam", "research", embeddings)
analogy("btech", "student", "phd", embeddings)



#task4
import matplotlib.pyplot as plt
import numpy as np

# Select some words (make sure they exist in vocab)
words = ["student", "research", "phd", "exam", "course", "project", "lab", "program"]

vectors = []
labels = []

for w in words:
    if w in word2idx:
        vectors.append(embeddings[word2idx[w]])
        labels.append(w)

vectors = np.array(vectors)

# -------- PCA --------
mean = np.mean(vectors, axis=0)
vectors = vectors - mean

cov = np.cov(vectors.T)
eig_vals, eig_vecs = np.linalg.eig(cov)

# Take first 2 components
coords = np.dot(vectors, eig_vecs[:, :2])

# -------- Plot --------
plt.figure(figsize=(8,6))

for i, word in enumerate(labels):
    x, y = coords[i]
    plt.scatter(x, y)
    plt.text(x, y, word)

plt.title("Word Embeddings Visualization (PCA)")
plt.show()


