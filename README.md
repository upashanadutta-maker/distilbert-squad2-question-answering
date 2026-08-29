# Extractive Question Answering on SQuAD v2.0

Fine-tuning DistilBERT to extract answer spans from a passage, and to abstain when the passage contains no answer.

**Final result: 69.56 F1, 66.59 Exact Match** on the SQuAD v2.0 validation set (11,873 questions).

## Problem

Given a question and a passage, return the exact span of the passage that answers it. SQuAD v2.0 adds a harder requirement: roughly half the validation questions are deliberately unanswerable, written to look answerable, so the model must also learn when to return nothing.

## Dataset

- **130,319 training examples**, **11,873 validation examples**
- Train split: 33.4% unanswerable. Validation split: 50.1% unanswerable
- Answers are given as a character offset into the passage, not as token positions
- Source: [SQuAD v2.0](https://huggingface.co/datasets/rajpurkar/squad_v2)

## Approach

**Character-to-token alignment.** The dataset labels answers by character position; the model predicts token positions. Preprocessing bridges the two using the tokenizer's `offset_mapping`, which reports the character span each token was built from. Every label was verified by slicing the original context back out with the resolved token offsets and comparing it against the gold answer string.

**Sequence separation.** Question and passage are tokenized as a pair, and offsets restart at zero for the second sequence, so the same character index exists in both. Searching for the answer without first restricting to context tokens can produce a label pointing inside the question. `sequence_ids` is used to bound the search.

**Sliding windows.** Contexts run up to 3,710 characters, exceeding the 384-token input limit. Long contexts are split into overlapping windows with a 128-token stride, so an answer falling near a boundary is fully contained in at least one window. 130,319 examples produced 131,754 training features.

**No-answer labelling.** Unanswerable examples, and windows that do not contain their example's answer, are labelled to position 0 (`[CLS]`). 34.0% of training features carry this label.

**Postprocessing.** At inference the top 20 start and top 20 end positions are paired, discarding spans that end before they start, exceed 30 tokens, or land outside the context. The best remaining span is returned only if its score exceeds the model's `[CLS]` score by a tuned threshold.

## Training

| Setting | Value |
|---|---|
| Model | `distilbert-base-uncased` |
| Max sequence length | 384 |
| Stride | 128 |
| Optimizer | AdamW, lr 3e-5 |
| Schedule | Linear decay, no warmup |
| Batch size | 16 |
| Epochs | 2 (16,470 steps) |
| Hardware | Kaggle T4, 2h41m |

Loss fell from 2.61 to 0.84. A 2,000-row sanity run was completed first to confirm the labels were correct before committing full GPU time.

## Results

Threshold sweep on the no-answer decision:

| Null threshold | EM | F1 | F1 (answerable) | F1 (unanswerable) |
|---|---|---|---|---|
| −2 | 62.07 | 65.81 | 79.27 | 52.38 |
| −1 | 64.45 | 68.04 | 76.73 | 59.38 |
| 0 | 65.72 | 69.04 | 72.97 | 65.13 |
| **1** | **66.59** | **69.56** | 67.97 | 71.15 |
| 2 | 66.89 | 69.54 | 62.35 | 76.72 |

The threshold controls how much a candidate answer must outscore abstention. Raising it monotonically improves performance on unanswerable questions and degrades it on answerable ones. Overall F1 peaks where the two curves cross, at threshold 1.

Tuning is necessary rather than cosmetic: the model trains on data that is 33% unanswerable and is evaluated on data that is 50% unanswerable, so the default threshold of 0 is not the optimum for the evaluation distribution.

Exact Match and F1 are identical on the unanswerable half, because the only correct output is an empty string and no partial overlap is possible. On the answerable half the 5-point gap between them reflects predictions that capture most of the correct span but include or omit a word.

## Evaluation Notes

The final reported score is a validation-tuned result, not an untouched test-set score.

SQuAD v2.0 contains both answerable and unanswerable questions. The validation split is approximately 50% unanswerable, so an "always predict no answer" baseline would score roughly 50 EM / 50 F1.

The no-answer threshold was tuned on the validation set to balance answerable and unanswerable performance. The selected threshold produced:

- F1: 69.56
- Exact Match: 66.59

Because threshold selection and final reporting use the same validation set, these metrics should be interpreted as validation performance rather than an unbiased held-out test estimate.

## Setup and Run

Clone the repository and install the dependencies:

```bash
git clone https://github.com/upashanadutta-maker/distilbert-squad2-question-answering.git
cd distilbert-squad2-question-answering
pip install -r requirements.txt`
```
### Model Checkpoint

The trained DistilBERT checkpoint is not stored in this repository due to model size. The notebook reproduces the full fine-tuning and evaluation workflow and saves the trained checkpoint locally after each epoch.
## Tech Stack

Python · PyTorch · Hugging Face Transformers · Datasets · Evaluate

## Notes

This is a well-established benchmark task. What the notebook documents is the methodology: the character-to-token alignment and its verification, the handling of long contexts, the abstention mechanism, and the threshold tuning that the headline number depends on. The training loop is written manually rather than using `Trainer`.
