# Hypothesis Testing Using Language Models

This project investigates key linguistic hypotheses using n-gram language models and statistical analysis of corpus data. The research is grounded in probabilistic theories of language and explores whether language exhibits properties of efficient communication systems.

## Project Overview

The project consists of three main research questions:

### **Question 1 & 2: Language Model Acceptability**
Tests whether probabilities from n-gram language models (trained on the Brown corpus) correlate with human judgments of sentence acceptability from the British National Corpus (BNC).

- Trains unigram, bigram, and trigram language models
- Computes multiple probability-based scores (logprob, average logprob, SLOR)
- Measures Spearman rank correlations against human acceptability ratings
- Tests across different rating normalization schemes (raw and MOP-normalized)

### **Question 3: Word Length and Efficiency**
Investigates the Piantadosi et al. (2011) hypothesis that word lengths are optimized for efficient communication, balancing informativeness with brevity.

- Analyzes relationship between word length and frequency
- Computes information content (contextual surprisal) for words
- Performs regression analysis: predicting length from frequency vs. information content
- Examines shortest words and their characteristics

## Repository Structure

```
├── README.md                          # This file
├── report.pdf                         # Final project report
├── assignment_doc.pdf                 # Original assignment specifications
├── solution_q1_q2.py                  # Q1/Q2 implementation
├── solution_q3.py                     # Q3 implementation
├── solution_extra_gpt2.py             # GPT-2 variant experiments
├── bnc.csv                            # British National Corpus data (sentences + ratings)
│
├── outputs/                           # Q1/Q2 and Q3 results
│   ├── brown-train-lower.txt          # Lowercased Brown training data
│   ├── bnc-sentences-lower.txt        # BNC sentences for language model scoring
│   ├── brown-unigram.lm               # Trained unigram model
│   ├── brown-bigram-kn.lm             # Trained bigram model (Kneser-Ney smoothing)
│   ├── brown-trigram-kn.lm            # Trained trigram model (Kneser-Ney smoothing)
│   ├── q1_q2_sentence_scores.csv      # BNC with computed language model scores
│   ├── q1_q2_spearman_results.csv     # Correlation results for Q1/Q2
│   ├── q3_word_statistics.csv         # Word statistics (length, frequency, IC)
│   ├── q3_length_counts.csv           # Distribution of word lengths
│   ├── q3_regression_results.csv      # Regression analysis results
│   ├── q3_shortest_words.csv          # Most frequent single-letter words
│   ├── q3_pearson_length_frequency.txt # Correlation between length and frequency
│   └── q3_*.png                       # Visualizations (histograms, scatter plots)
│
├── outputs_gpt2/                      # Same outputs for GPT-2 variant
│   └── extra_q3_gpt2_*.csv/png        # GPT-2 analysis results
│
└── srilm/                             # SRILM toolkit
    ├── ngram                          # N-gram scoring executable
    ├── ngram-count                    # N-gram model training executable
    └── browndata/
        ├── brown-train.txt            # Brown corpus training set
        ├── brown-dev.txt              # Brown corpus development set
        └── brown-test.txt             # Brown corpus test set
```

## Data Sources

- **Brown Corpus**: Standard English corpus with ~1M words, split into training/dev/test sets
- **BNC (British National Corpus)**: CSV file containing English sentences with human acceptability ratings across different annotation schemes (MOP2, MOP4, MOP100)

## Key Files Explained

### `solution_q1_q2.py`
Addresses the main research question: *Do language model probabilities predict human acceptability judgments?*

**Process:**
1. Loads Brown training corpus and BNC test sentences
2. Trains 3 n-gram models with Kneser-Ney smoothing
3. Scores each BNC sentence using these models
4. Computes normalized SLOR (Syntactic Log-Odds Ratio)
5. Calculates Spearman rank correlations with human ratings
6. Outputs results for hypothesis testing

**Key Output**: `q1_q2_spearman_results.csv` showing correlation coefficients and p-values

### `solution_q3.py`
Tests the efficient communication hypothesis: *Are word lengths optimized for information transmission?*

**Process:**
1. Loads combined BNC + Brown corpus text
2. Tokenizes and computes word statistics
3. Estimates unigram information content (frequency-based)
4. Calculates trigram-based information content (contextual surprisal)
5. Performs linear regression analysis
6. Generates visualizations of word length distribution

**Key Outputs**: 
- `q3_regression_results.csv`: R² and RMSE comparing frequency vs. information content as predictors
- `q3_pearson_length_frequency.txt`: Correlation between word length and frequency
- Histogram and scatter plots showing relationships

### `solution_extra_gpt2.py`
Extended analysis using GPT-2 language model probabilities instead of n-gram models, exploring whether neural models show similar patterns.

## Running the Analysis

### Prerequisites
- Python 3.7+
- Required packages: `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`
- SRILM tools (included in `srilm/` directory)

### Installation

```bash
# Install Python dependencies
pip install pandas numpy scipy scikit-learn matplotlib

# Ensure SRILM executables are available
chmod +x srilm/ngram srilm/ngram-count  # On Linux/Mac
```

### Execute Analysis

```bash
# Run Q1/Q2 analysis
python solution_q1_q2.py

# Run Q3 analysis
python solution_q3.py

# Run GPT-2 variant (requires transformers library)
pip install transformers torch
python solution_extra_gpt2.py
```

All results will be saved to `outputs/` and `outputs_gpt2/` directories.

## Results Summary

### Q1/Q2 Findings
The analysis measures whether n-gram model probabilities serve as predictors of human acceptability judgments. Results include:
- Spearman correlations for unigram, bigram, and trigram models
- Comparison of raw vs. normalized ratings
- Statistical significance testing (p-values)

### Q3 Findings
Investigates whether word length is optimized for efficient communication:
- Pearson correlation between word length and frequency
- Regression analysis: frequency vs. information content as predictors of length
- Distribution analysis of English word lengths

## References

- Lau, J. H., Clark, A., & Lappin, S. (2016). Grammaticality, acceptability, and probability: A probabilistic view of linguistic knowledge. *Cognitive Science*, 41(5), 1202-1241.
- Piantadosi, S. T., Tily, H., & Gibson, E. (2011). Word lengths are optimized for efficient communication. *PNAS*, 108(9), 3526-3529.

## Notes

- Language models use Kneser-Ney smoothing for robust probability estimation
- SLOR (Syntactic Log-Odds Ratio) normalizes for sentence length bias
- Z-score normalization applied per rating scheme to handle rating scale differences
- Information content estimated using add-α smoothing (α=0.1) for trigram probabilities
