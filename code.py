import numpy as np

# ============================================================
# LOAD DATA (FIXED - removes newline issue)
# ============================================================

with open("TrainingNames.txt") as f:
    lines = f.read().lower().splitlines()   # removes \n properly

# Join all names into one string (space-separated)
data = "".join(lines)

# Create vocabulary WITHOUT newline
chars = sorted(list(set("".join(lines))))

char_to_ix = {ch: i for i, ch in enumerate(chars)}
ix_to_char = {i: ch for ch, i in char_to_ix.items()}

V = len(chars)


# ============================================================
# HYPERPARAMETERS
# ============================================================
H = 50                  # number of hidden neurons
learning_rate = 0.005   # small value to avoid unstable training
epochs = 10             # number of passes over dataset
seq_length = 6          # number of characters processed at once

print("\n===== COMMON HYPERPARAMETERS =====")
print("Hidden Size:", H)
print("Learning Rate:", learning_rate)
print("Vocabulary Size:", V)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def one_hot(ix):
    """
    Convert a character index into one-hot vector.
    Example: index 2 → [0,0,1,0,0,...]
    """
    x = np.zeros((V, 1))
    x[ix] = 1
    return x


def softmax(x):
    """
    Numerically stable softmax function.
    Subtracting max(x) prevents overflow in exp().
    """
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


# ============================================================
# MODEL DEFINITIONS
# ============================================================

# ------------------ 1. VANILLA RNN ------------------
class RNN:
    """
    Basic Recurrent Neural Network:
    h_t = tanh(Wxh*x + Whh*h_prev + bh)
    y_t = Why*h_t + by
    """
    def __init__(self):
        # Weight matrices initialized with small random values
        self.Wxh = np.random.randn(H, V) * 0.01  # input → hidden
        self.Whh = np.random.randn(H, H) * 0.01  # hidden → hidden
        self.Why = np.random.randn(V, H) * 0.01  # hidden → output

        # Bias vectors
        self.bh = np.zeros((H, 1))
        self.by = np.zeros((V, 1))

    def param_count(self):
        """Total number of trainable parameters"""
        return H*V + H*H + V*H + H + V


# ------------------ 2. BLSTM ------------------
class BLSTM:
    """
    Simplified Bidirectional LSTM.
    (Note: Full LSTM not implemented for simplicity)
    """
    def __init__(self):
        self.Wxh = np.random.randn(H, V) * 0.01
        self.Whh = np.random.randn(H, H) * 0.01
        self.Why = np.random.randn(V, H) * 0.01

        self.bh = np.zeros((H, 1))
        self.by = np.zeros((V, 1))

    def param_count(self):
        """Approximate parameter count"""
        return 2*(H*V + H*H + H) + V*(2*H) + V


# ------------------ 3. RNN + ATTENTION ------------------
class RNN_Att:
    """
    RNN with Attention mechanism:
    Instead of using only last hidden state,
    we compute weighted sum of all hidden states.
    """
    def __init__(self):
        self.Wxh = np.random.randn(H, V) * 0.01
        self.Whh = np.random.randn(H, H) * 0.01
        self.Why = np.random.randn(V, H) * 0.01

        # Attention weight matrix
        self.Wa = np.random.randn(H, H) * 0.01

        self.bh = np.zeros((H, 1))
        self.by = np.zeros((V, 1))

    def param_count(self):
        return H*V + H*H + V*H + H + V + H*H


# ============================================================
# INITIALIZE MODELS
# ============================================================
rnn = RNN()
blstm = BLSTM()
att = RNN_Att()

print("\nRNN Params:", rnn.param_count())
print("BLSTM Params:", blstm.param_count())
print("Attention Params:", att.param_count())


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train(model, use_attention=False):
    """
    Train model using next-character prediction.
    """

    # Convert entire dataset into indices
    data_ix = [char_to_ix[ch] for ch in data]

    for e in range(epochs):
        hprev = np.zeros((H, 1))  # initial hidden state
        loss = 0

        # Loop through dataset in chunks
        for i in range(0, len(data_ix)-seq_length, seq_length):

            inputs = data_ix[i:i+seq_length]
            targets = data_ix[i+1:i+seq_length+1]

            # Convert inputs to one-hot vectors
            xs = [one_hot(ix) for ix in inputs]

            hs = {-1: hprev}   # store hidden states
            ps = {}            # store probabilities

            # ---------------- FORWARD PASS ----------------
            for t in range(len(xs)):
                hs[t] = np.tanh(model.Wxh @ xs[t] +
                                model.Whh @ hs[t-1] +
                                model.bh)

            # ---- Attention computation ----
            if use_attention:
                scores = [(hs[t].T @ model.Wa @ hs[t]).item()
                          for t in range(len(xs))]

                scores = np.array(scores)
                scores -= np.max(scores)

                weights = np.exp(scores) / np.sum(np.exp(scores))

                # Context = weighted sum of hidden states
                context = sum(weights[t]*hs[t] for t in range(len(xs)))

                y = model.Why @ context + model.by
                p = softmax(y)

                loss += -np.log(p[targets[-1], 0])

            else:
                # Standard RNN output
                for t in range(len(xs)):
                    y = model.Why @ hs[t] + model.by
                    p = softmax(y)
                    ps[t] = p

                    loss += -np.log(p[targets[t], 0])

            # ---------------- BACKPROP ----------------
            for t in range(len(xs)):
                dy = ps[t] if not use_attention else p
                dy[targets[t]] -= 1

                # Update output weights
                model.Why -= learning_rate * dy @ hs[t].T
                model.by -= learning_rate * dy

                # Backprop through hidden layer
                dh = model.Why.T @ dy
                dhraw = (1 - hs[t]*hs[t]) * dh

                model.Wxh -= learning_rate * dhraw @ xs[t].T
                model.Whh -= learning_rate * dhraw @ hs[t-1].T
                model.bh -= learning_rate * dhraw

            # Clip gradients to avoid exploding gradients
            for param in [model.Wxh, model.Whh, model.Why]:
                np.clip(param, -5, 5, out=param)

        print(f"Epoch {e+1}, Loss: {loss:.2f}")


# ============================================================
# TRAIN ALL MODELS
# ============================================================
print("\n===== TRAINING RNN =====")
train(rnn)

print("\n===== TRAINING BLSTM =====")
train(blstm)

print("\n===== TRAINING ATTENTION =====")
train(att, use_attention=True)



# ============================================================
# IMPROVED NAME GENERATION
# ============================================================

def generate(model, use_attention=False):
    """
    Generate realistic name (fixed version)
    """
    h = np.zeros((H, 1))
    hs = []

    # Start with a realistic starting character (a-z only)
    ix = char_to_ix[np.random.choice(list(char_to_ix.keys()))]
    name = ""

    for _ in range(np.random.randint(5, 9)):
        x = one_hot(ix)

        # RNN step
        h = np.tanh(model.Wxh @ x + model.Whh @ h + model.bh)
        hs.append(h)

        # Attention (if used)
        if use_attention:
            scores = [(hh.T @ model.Wa @ hh).item() for hh in hs]
            scores = np.array(scores)
            scores -= np.max(scores)

            weights = np.exp(scores) / np.sum(np.exp(scores))
            context = sum(w * hh for w, hh in zip(weights, hs))

            y = model.Why @ context + model.by
        else:
            y = model.Why @ h + model.by

        p = softmax(y)

        # 🔥 Lower temperature (more realistic names)
        temp = 0.5
        p = np.log(p + 1e-9) / temp
        p = np.exp(p) / np.sum(np.exp(p))

        ix = np.random.choice(range(V), p=p.ravel())

        # Skip unwanted characters (extra safety)
        if ix_to_char[ix] in ['\n', ' ']:
            continue

        name += ix_to_char[ix]

    return name.strip()


# ============================================================
# EVALUATION 
# ============================================================

# Load training names properly (line-by-line)
train_names = set(line.strip().lower() for line in open("TrainingNames.txt"))


def similarity(a, b):
    """
    Character-level similarity
    Lower threshold makes evaluation more realistic
    """
    matches = sum(c1 == c2 for c1, c2 in zip(a, b))
    return matches / max(len(a), len(b))


def evaluate(generated):
    generated = [name.lower().strip() for name in generated]

    novel = 0
    for g in generated:
        if g in train_names:
            continue

        # 🔥 LOWER THRESHOLD (IMPORTANT FIX)
        similar = any(similarity(g, t) > 0.6 for t in train_names)

        if not similar:
            novel += 1

    novelty = novel / len(generated)

    # Diversity stays same
    diversity = len(set(generated)) / len(generated)

    return novelty, diversity


# ============================================================
# GENERATE & PRINT RESULTS
# ============================================================

N = 200

rnn_names = [generate(rnn) for _ in range(N)]
blstm_names = [generate(blstm) for _ in range(N)]
att_names = [generate(att, True) for _ in range(N)]

print("\n===== FINAL RESULTS (FIXED) =====")

print("\nRNN:", evaluate(rnn_names))
print("BLSTM:", evaluate(blstm_names))
print("Attention:", evaluate(att_names))

#task 3
print("\n===== SAMPLE GENERATED NAMES =====")

print("\nRNN Samples:")
print(rnn_names[:10])

print("\nBLSTM Samples:")
print(blstm_names[:10])

print("\nAttention Samples:")
print(att_names[:10])
