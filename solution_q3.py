import os
import re
import math
import collections
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

BNC = "./bnc.csv"
BROWN_FILES = [
    "./srilm/browndata/brown-train.txt",
    "./srilm/browndata/brown-dev.txt",
    "./srilm/browndata/brown-test.txt"
]

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokenize(text):
    return TOKEN_RE.findall(str(text).lower())


def letter_length(word):
    return sum(ch.isalpha() for ch in word)


# -----------------------------
# 1. Load BNC + Brown
# -----------------------------
texts = []

bnc = pd.read_csv(BNC, sep="\t")
texts.extend(bnc["text"].astype(str).str.lower().tolist())

for path in BROWN_FILES:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        texts.extend(f.read().lower().splitlines())

sentences = []

for line in texts:
    toks = tokenize(line)
    toks = [t for t in toks if letter_length(t) > 0]
    if toks:
        sentences.append(toks)

all_tokens = [tok for sent in sentences for tok in sent]

freq = collections.Counter(all_tokens)
total_tokens = len(all_tokens)
vocab_size = len(freq)

print("Total tokens:", total_tokens)
print("Vocabulary size:", vocab_size)

# -----------------------------
# 2. Word length and frequency table
# -----------------------------
rows = []

for word, count in freq.items():
    rows.append({
        "word": word,
        "length": letter_length(word),
        "frequency": count,
        "log10_frequency": math.log10(count),
        "unigram_information": -math.log2(count / total_tokens)
    })

word_df = pd.DataFrame(rows)

# -----------------------------
# 3. Define information content
# -----------------------------
# Definition:
# Information content of a word = average contextual surprisal:
# IC(w) = average over occurrences of -log2 P(w | previous two words)
#
# We estimate P(w | context) using trigram counts with add-alpha smoothing.

alpha = 0.1

context_counts = collections.Counter()
trigram_counts = collections.Counter()

for sent in sentences:
    padded = ["<s>", "<s>"] + sent
    for i in range(2, len(padded)):
        context = (padded[i - 2], padded[i - 1])
        word = padded[i]

        context_counts[context] += 1
        trigram_counts[(context, word)] += 1

surprisal_sum = collections.defaultdict(float)
surprisal_count = collections.Counter()

for sent in sentences:
    padded = ["<s>", "<s>"] + sent
    for i in range(2, len(padded)):
        context = (padded[i - 2], padded[i - 1])
        word = padded[i]

        prob = (trigram_counts[(context, word)] + alpha) / (
            context_counts[context] + alpha * vocab_size
        )

        surprisal = -math.log2(prob)

        surprisal_sum[word] += surprisal
        surprisal_count[word] += 1

word_df["information_content"] = word_df["word"].apply(
    lambda w: surprisal_sum[w] / surprisal_count[w]
)

word_df.to_csv(f"{OUT_DIR}/q3_word_statistics.csv", index=False)

# -----------------------------
# 4. Histogram of word lengths
# -----------------------------
length_counts = word_df.groupby("length").size().reset_index(name="num_words")
length_counts.to_csv(f"{OUT_DIR}/q3_length_counts.csv", index=False)

plt.figure(figsize=(8, 5))
plt.bar(length_counts["length"], length_counts["num_words"])
plt.xlabel("Word length in letters")
plt.ylabel("Number of word types")
plt.title("Histogram of word lengths")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/q3_histogram_word_lengths.png", dpi=300)
plt.close()

# -----------------------------
# 5. Regression comparison
# -----------------------------
def regression_report(predictor):
    X = word_df[[predictor]].values
    y = word_df["length"].values

    model = LinearRegression()
    model.fit(X, y)

    pred = model.predict(X)

    return {
        "predictor": predictor,
        "r2": r2_score(y, pred),
        "rmse": mean_squared_error(y, pred) ** 0.5,
        "coefficient": model.coef_[0],
        "intercept": model.intercept_
    }


regression_results = pd.DataFrame([
    regression_report("log10_frequency"),
    regression_report("information_content")
])

print("\nRegression results:")
print(regression_results.to_string(index=False))

regression_results.to_csv(f"{OUT_DIR}/q3_regression_results.csv", index=False)

# -----------------------------
# 6. Shortest words
# -----------------------------
min_len = word_df["length"].min()
shortest_words = word_df[word_df["length"] == min_len].sort_values(
    by="frequency", ascending=False
)

print("\nShortest words:")
print(shortest_words.head(30).to_string(index=False))

shortest_words.to_csv(f"{OUT_DIR}/q3_shortest_words.csv", index=False)

# -----------------------------
# 7. Pearson correlation between length and frequency
# -----------------------------
r, p = pearsonr(word_df["length"], word_df["frequency"])
print("\nPearson correlation between length and frequency:")
print("r =", r)
print("p =", p)

with open(f"{OUT_DIR}/q3_pearson_length_frequency.txt", "w") as f:
    f.write(f"Pearson r between word length and frequency = {r}\n")
    f.write(f"p-value = {p}\n")

# -----------------------------
# 8. Plot length vs frequency
# -----------------------------
plt.figure(figsize=(8, 5))
plt.scatter(word_df["length"], word_df["frequency"], alpha=0.3)
plt.xlabel("Word length")
plt.ylabel("Frequency")
plt.title("Word length vs frequency")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/q3_length_vs_frequency.png", dpi=300)
plt.close()

# -----------------------------
# 9. Plot log10(length) vs log10(frequency)
# -----------------------------
word_df["log10_length"] = np.log10(word_df["length"])
word_df["log10_frequency"] = np.log10(word_df["frequency"])

plt.figure(figsize=(8, 5))
plt.scatter(word_df["log10_length"], word_df["log10_frequency"], alpha=0.3)
plt.xlabel("log10(word length)")
plt.ylabel("log10(frequency)")
plt.title("log10(word length) vs log10(frequency)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/q3_log_length_vs_log_frequency.png", dpi=300)
plt.close()

# -----------------------------
# 10. Plot log10(length) vs information content
# -----------------------------
plt.figure(figsize=(8, 5))
plt.scatter(word_df["log10_length"], word_df["information_content"], alpha=0.3)
plt.xlabel("log10(word length)")
plt.ylabel("Information content")
plt.title("log10(word length) vs information content")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/q3_log_length_vs_information_content.png", dpi=300)
plt.close()

print("\nSaved all Q3 outputs in outputs/")