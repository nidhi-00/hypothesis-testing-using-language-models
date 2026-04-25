import os
import re
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# -----------------------------
# Paths
# -----------------------------
NGRAM = "./srilm/ngram"
NGRAM_COUNT = "./srilm/ngram-count"

TRAIN = "./srilm/browndata/brown-train.txt"
BNC = "./bnc.csv"

OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_LOWER = f"{OUT_DIR}/brown-train-lower.txt"
BNC_SENTENCES = f"{OUT_DIR}/bnc-sentences-lower.txt"

TRIGRAM_LM = f"{OUT_DIR}/brown-trigram-kn.lm"
BIGRAM_LM = f"{OUT_DIR}/brown-bigram-kn.lm"
UNIGRAM_LM = f"{OUT_DIR}/brown-unigram.lm"


def lowercase_file(input_path, output_path):
    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().lower()

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)


def run_cmd(cmd):
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        raise RuntimeError("Command failed.")

    return result


def train_lm(order, output_lm):
    cmd = [
        NGRAM_COUNT,
        "-order", str(order),
        "-text", TRAIN_LOWER,
        "-lm", output_lm,
        "-kndiscount",
        "-interpolate",
        "-unk"
    ]
    run_cmd(cmd)


def score_sentences(lm_path):
    cmd = [
        NGRAM,
        "-lm", lm_path,
        "-ppl", BNC_SENTENCES,
        "-debug", "1",
        "-unk"
    ]

    result = run_cmd(cmd)
    output = result.stdout

    # Extract sentence-level word count and logprob.
    pattern = r"1 sentences,\s+(\d+) words,\s+\d+ OOVs\s*\n\d+ zeroprobs, logprob=\s+(-?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)"
    matches = re.findall(pattern, output)

    word_counts = np.array([int(m[0]) for m in matches])
    log_probs = np.array([float(m[1]) for m in matches])

    return word_counts, log_probs


# -----------------------------
# 1. Prepare lower-case Brown train
# -----------------------------
lowercase_file(TRAIN, TRAIN_LOWER)

# -----------------------------
# 2. Load BNC and keep English rows
# -----------------------------
bnc = pd.read_csv(BNC, sep="\t")

# The file contains multiple language labels, so we keep English.
# This matches the assignment's "English BNC dataset" wording.
bnc = bnc[bnc["language"] == "en"].copy().reset_index(drop=True)

# Optional but useful: normalize rating scales because MOP2/MOP4 use 1-4,
# while MOP100 uses 0-100.
bnc["rating_z_by_mop"] = bnc.groupby("MOP")["mean_rating"].transform(
    lambda x: (x - x.mean()) / x.std()
)

with open(BNC_SENTENCES, "w", encoding="utf-8") as f:
    for sent in bnc["text"].astype(str):
        f.write(sent.lower().strip() + "\n")

# -----------------------------
# 3. Train language models
# -----------------------------
train_lm(order=3, output_lm=TRIGRAM_LM)
train_lm(order=2, output_lm=BIGRAM_LM)
train_lm(order=1, output_lm=UNIGRAM_LM)

# -----------------------------
# 4. Score BNC sentences
# -----------------------------
n_tri, logp_tri = score_sentences(TRIGRAM_LM)
n_bi, logp_bi = score_sentences(BIGRAM_LM)
n_uni, logp_uni = score_sentences(UNIGRAM_LM)

assert len(logp_tri) == len(bnc)
assert len(logp_bi) == len(bnc)
assert len(logp_uni) == len(bnc)

# -----------------------------
# 5. Compute required scores
# -----------------------------
bnc["trigram_logprob"] = logp_tri
bnc["trigram_avg_logprob"] = logp_tri / n_tri

# Assignment defines SLOR as log P_model - log P_unigram.
# I also divide by n because the standard SLOR is length-normalized.
bnc["trigram_slor"] = (logp_tri - logp_uni) / n_tri

bnc["bigram_logprob"] = logp_bi
bnc["bigram_avg_logprob"] = logp_bi / n_bi
bnc["bigram_slor"] = (logp_bi - logp_uni) / n_bi

# -----------------------------
# 6. Spearman correlations
# -----------------------------
score_cols = [
    "trigram_logprob",
    "trigram_avg_logprob",
    "trigram_slor",
    "bigram_logprob",
    "bigram_avg_logprob",
    "bigram_slor"
]

rows = []

for col in score_cols:
    rho_raw, p_raw = spearmanr(bnc[col], bnc["mean_rating"])
    rho_z, p_z = spearmanr(bnc[col], bnc["rating_z_by_mop"])

    rows.append({
        "score": col,
        "spearman_with_raw_mean_rating": rho_raw,
        "p_raw": p_raw,
        "spearman_with_mop_normalized_rating": rho_z,
        "p_normalized": p_z
    })

results = pd.DataFrame(rows)
print("\nSpearman correlation results:")
print(results.to_string(index=False))

results.to_csv(f"{OUT_DIR}/q1_q2_spearman_results.csv", index=False)
bnc.to_csv(f"{OUT_DIR}/q1_q2_sentence_scores.csv", index=False)

print("\nSaved:")
print(f"- {OUT_DIR}/q1_q2_spearman_results.csv")
print(f"- {OUT_DIR}/q1_q2_sentence_scores.csv")