import os
import re
import math
import collections
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from tqdm import tqdm
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from transformers import GPT2TokenizerFast, GPT2LMHeadModel


# ============================================================
# CONFIG
# ============================================================

OUT_DIR = "./outputs_gpt2"
os.makedirs(OUT_DIR, exist_ok=True)

BNC = "./bnc.csv"

BROWN_FILES = [
    "./srilm/browndata/brown-train.txt",
    "./srilm/browndata/brown-dev.txt",
    "./srilm/browndata/brown-test.txt"
]

BROWN_TRAIN = "./srilm/browndata/brown-train.txt"

MODEL_NAME = "gpt2"

# For quick testing on laptop, set this to a small number like 200.
# For final extra credit, set it to None.
MAX_Q3_SENTENCES = None

# GPT-2 small works with 1024 tokens max.
MAX_GPT2_TOKENS = 900

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", DEVICE)


# ============================================================
# BASIC HELPERS
# ============================================================

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def simple_words(text):
    return WORD_RE.findall(str(text).lower())


def word_length(word):
    return sum(ch.isalpha() for ch in word)


def load_bnc():
    bnc = pd.read_csv(BNC, sep="\t")

    if "language" in bnc.columns:
        bnc = bnc[bnc["language"] == "en"].copy()

    bnc = bnc.reset_index(drop=True)

    if "MOP" in bnc.columns:
        bnc["rating_z_by_mop"] = bnc.groupby("MOP")["mean_rating"].transform(
            lambda x: (x - x.mean()) / x.std()
        )
    else:
        bnc["rating_z_by_mop"] = bnc["mean_rating"]

    return bnc


def build_brown_unigram_counts():
    counter = collections.Counter()

    with open(BROWN_TRAIN, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            counter.update(simple_words(line))

    total = sum(counter.values())
    vocab = len(counter)

    return counter, total, vocab


def unigram_logprob_sentence(sentence, counter, total, vocab, alpha=0.1):
    words = simple_words(sentence)

    if len(words) == 0:
        return 0.0, 0

    logp = 0.0

    for w in words:
        prob = (counter[w] + alpha) / (total + alpha * vocab)
        logp += math.log(prob)

    return logp, len(words)


# ============================================================
# LOAD GPT-2
# ============================================================

tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)

tokenizer.pad_token = tokenizer.eos_token
model.to(DEVICE)
model.eval()


# ============================================================
# GPT-2 SENTENCE SCORING FOR Q1 + Q2
# ============================================================

@torch.no_grad()
def gpt2_sentence_logprob(sentence):
    """
    Returns:
        total_logprob: natural log probability of the sentence under GPT-2
        token_count: number of GPT-2 target tokens scored
    """

    sentence = str(sentence).strip().lower()

    if len(sentence) == 0:
        return 0.0, 0

    encoded = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_GPT2_TOKENS,
        add_special_tokens=False
    )

    input_ids = encoded["input_ids"].to(DEVICE)

    # Prepend EOS/BOS token so that the first real token can be predicted.
    bos = torch.tensor([[tokenizer.eos_token_id]], device=DEVICE)
    input_ids = torch.cat([bos, input_ids], dim=1)

    outputs = model(input_ids)
    logits = outputs.logits

    # Predict token t using logits from position t-1.
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(
        dim=-1,
        index=shift_labels.unsqueeze(-1)
    ).squeeze(-1)

    total_logprob = token_log_probs.sum().item()
    token_count = shift_labels.numel()

    return total_logprob, token_count


def run_q1_q2_gpt2():
    print("\n================ Q1 + Q2: GPT-2 sentence scoring ================")

    bnc = load_bnc()

    unigram_counter, unigram_total, unigram_vocab = build_brown_unigram_counts()

    gpt2_logps = []
    gpt2_token_counts = []
    unigram_logps = []
    word_counts = []

    for sent in tqdm(bnc["text"].astype(str), desc="Scoring BNC sentences with GPT-2"):
        g_logp, g_tok_count = gpt2_sentence_logprob(sent)
        u_logp, w_count = unigram_logprob_sentence(
            sent,
            unigram_counter,
            unigram_total,
            unigram_vocab
        )

        gpt2_logps.append(g_logp)
        gpt2_token_counts.append(g_tok_count)
        unigram_logps.append(u_logp)
        word_counts.append(max(w_count, 1))

    bnc["gpt2_logprob"] = gpt2_logps

    # Average per word, to stay close to assignment wording.
    bnc["gpt2_avg_logprob_per_word"] = np.array(gpt2_logps) / np.array(word_counts)

    # Neural SLOR approximation:
    # GPT-2 sentence logprob minus Brown unigram word logprob, normalized by word count.
    bnc["gpt2_slor"] = (
        np.array(gpt2_logps) - np.array(unigram_logps)
    ) / np.array(word_counts)

    score_cols = [
        "gpt2_logprob",
        "gpt2_avg_logprob_per_word",
        "gpt2_slor"
    ]

    rows = []

    for col in score_cols:
        rho_raw, p_raw = spearmanr(bnc[col], bnc["mean_rating"])
        rho_norm, p_norm = spearmanr(bnc[col], bnc["rating_z_by_mop"])

        rows.append({
            "score": col,
            "spearman_with_raw_mean_rating": rho_raw,
            "p_raw": p_raw,
            "spearman_with_mop_normalized_rating": rho_norm,
            "p_normalized": p_norm
        })

    results = pd.DataFrame(rows)

    print("\nGPT-2 Spearman results:")
    print(results.to_string(index=False))

    bnc.to_csv(f"{OUT_DIR}/extra_q1_q2_gpt2_sentence_scores.csv", index=False)
    results.to_csv(f"{OUT_DIR}/extra_q1_q2_gpt2_spearman_results.csv", index=False)

    print("\nSaved:")
    print(f"- {OUT_DIR}/extra_q1_q2_gpt2_sentence_scores.csv")
    print(f"- {OUT_DIR}/extra_q1_q2_gpt2_spearman_results.csv")

    return bnc, results


# ============================================================
# Q3 EXTRA: GPT-2 INFORMATION CONTENT
# ============================================================

def load_combined_sentences_for_q3():
    texts = []

    bnc = pd.read_csv(BNC, sep="\t")
    texts.extend(bnc["text"].astype(str).str.lower().tolist())

    for path in BROWN_FILES:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            texts.extend(f.read().lower().splitlines())

    sentences = []

    for line in texts:
        words = simple_words(line)
        words = [w for w in words if word_length(w) > 0]

        if len(words) > 0:
            sentences.append(words)

    if MAX_Q3_SENTENCES is not None:
        sentences = sentences[:MAX_Q3_SENTENCES]

    return sentences


@torch.no_grad()
def gpt2_word_surprisals_for_sentence(words):
    """
    Computes GPT-2 contextual surprisal for each word in a sentence.

    Because GPT-2 uses subword tokens, the surprisal of a word is defined as
    the sum of the negative log-probabilities of all GPT-2 subword tokens
    belonging to that word.
    """

    if len(words) == 0:
        return []

    encoded = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_GPT2_TOKENS,
        add_special_tokens=False
    )

    word_ids = encoded.word_ids(batch_index=0)
    input_ids = encoded["input_ids"].to(DEVICE)

    if input_ids.shape[1] == 0:
        return []

    # Prepend BOS/EOS token.
    bos = torch.tensor([[tokenizer.eos_token_id]], device=DEVICE)
    full_input_ids = torch.cat([bos, input_ids], dim=1)

    # Shift word ids to account for BOS.
    full_word_ids = [None] + word_ids

    outputs = model(full_input_ids)
    logits = outputs.logits

    shift_logits = logits[:, :-1, :]
    shift_labels = full_input_ids[:, 1:]

    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(
        dim=-1,
        index=shift_labels.unsqueeze(-1)
    ).squeeze(0).squeeze(-1)

    # token_log_probs[k] is log P(full_input_ids[k+1] | previous tokens)
    # So it corresponds to full_word_ids[k+1].
    word_surprisal = collections.defaultdict(float)

    for k, lp in enumerate(token_log_probs):
        wid = full_word_ids[k + 1]

        if wid is not None and wid < len(words):
            word_surprisal[wid] += -lp.item()

    result = []

    for i, w in enumerate(words):
        if i in word_surprisal:
            result.append((w, word_surprisal[i]))

    return result


def run_q3_gpt2():
    print("\n================ Q3 EXTRA: GPT-2 word information content ================")

    sentences = load_combined_sentences_for_q3()

    print("Number of sentences for Q3:", len(sentences))

    freq = collections.Counter()
    information_sum = collections.defaultdict(float)
    information_count = collections.Counter()

    for words in tqdm(sentences, desc="Computing GPT-2 word surprisals"):
        freq.update(words)

        word_surprisals = gpt2_word_surprisals_for_sentence(words)

        for word, surprisal in word_surprisals:
            information_sum[word] += surprisal
            information_count[word] += 1

    rows = []

    for word, count in freq.items():
        if information_count[word] == 0:
            continue

        rows.append({
            "word": word,
            "length": word_length(word),
            "frequency": count,
            "log10_frequency": math.log10(count),
            "information_content_gpt2": information_sum[word] / information_count[word]
        })

    word_df = pd.DataFrame(rows)

    word_df.to_csv(f"{OUT_DIR}/extra_q3_gpt2_word_statistics.csv", index=False)

    print("Vocabulary size after GPT-2 scoring:", len(word_df))

    # -----------------------------
    # Histogram of word lengths
    # -----------------------------
    length_counts = word_df.groupby("length").size().reset_index(name="num_words")
    length_counts.to_csv(f"{OUT_DIR}/extra_q3_gpt2_length_counts.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.bar(length_counts["length"], length_counts["num_words"])
    plt.xlabel("Word length in letters")
    plt.ylabel("Number of word types")
    plt.title("Histogram of word lengths")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/extra_q3_gpt2_histogram_word_lengths.png", dpi=300)
    plt.close()

    # -----------------------------
    # Regression comparison
    # -----------------------------
    def regression_report(predictor):
        X = word_df[[predictor]].values
        y = word_df["length"].values

        model_reg = LinearRegression()
        model_reg.fit(X, y)

        pred = model_reg.predict(X)

        return {
            "predictor": predictor,
            "r2": r2_score(y, pred),
            "rmse": mean_squared_error(y, pred) ** 0.5,
            "coefficient": model_reg.coef_[0],
            "intercept": model_reg.intercept_
        }

    regression_results = pd.DataFrame([
        regression_report("log10_frequency"),
        regression_report("information_content_gpt2")
    ])

    print("\nGPT-2 Q3 regression results:")
    print(regression_results.to_string(index=False))

    regression_results.to_csv(
        f"{OUT_DIR}/extra_q3_gpt2_regression_results.csv",
        index=False
    )

    # -----------------------------
    # Shortest words
    # -----------------------------
    min_len = word_df["length"].min()
    shortest_words = word_df[word_df["length"] == min_len].sort_values(
        by="frequency",
        ascending=False
    )

    print("\nShortest words:")
    print(shortest_words.head(30).to_string(index=False))

    shortest_words.to_csv(f"{OUT_DIR}/extra_q3_gpt2_shortest_words.csv", index=False)

    # -----------------------------
    # Pearson correlation
    # -----------------------------
    r, p = pearsonr(word_df["length"], word_df["frequency"])

    print("\nPearson correlation between length and frequency:")
    print("r =", r)
    print("p =", p)

    with open(f"{OUT_DIR}/extra_q3_gpt2_pearson_length_frequency.txt", "w") as f:
        f.write(f"Pearson r between word length and frequency = {r}\n")
        f.write(f"p-value = {p}\n")

    # -----------------------------
    # Plot length vs frequency
    # -----------------------------
    plt.figure(figsize=(8, 5))
    plt.scatter(word_df["length"], word_df["frequency"], alpha=0.3)
    plt.xlabel("Word length")
    plt.ylabel("Frequency")
    plt.title("Word length vs frequency")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/extra_q3_gpt2_length_vs_frequency.png", dpi=300)
    plt.close()

    # -----------------------------
    # Plot log10(length) vs log10(frequency)
    # -----------------------------
    word_df["log10_length"] = np.log10(word_df["length"])

    plt.figure(figsize=(8, 5))
    plt.scatter(word_df["log10_length"], word_df["log10_frequency"], alpha=0.3)
    plt.xlabel("log10(word length)")
    plt.ylabel("log10(frequency)")
    plt.title("log10(word length) vs log10(frequency)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/extra_q3_gpt2_log_length_vs_log_frequency.png", dpi=300)
    plt.close()

    # -----------------------------
    # Plot log10(length) vs GPT-2 information content
    # -----------------------------
    plt.figure(figsize=(8, 5))
    plt.scatter(
        word_df["log10_length"],
        word_df["information_content_gpt2"],
        alpha=0.3
    )
    plt.xlabel("log10(word length)")
    plt.ylabel("GPT-2 information content")
    plt.title("log10(word length) vs GPT-2 information content")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/extra_q3_gpt2_log_length_vs_information_content.png", dpi=300)
    plt.close()

    print("\nSaved all GPT-2 Q3 outputs in:", OUT_DIR)

    return word_df, regression_results


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    run_q1_q2_gpt2()
    run_q3_gpt2()