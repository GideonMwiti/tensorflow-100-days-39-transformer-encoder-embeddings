# Project 39: Transformer Encoder for Text Embeddings

This project builds a simplified **Transformer Encoder** from scratch in TensorFlow 2 and demonstrates the generation of **contextualized text embeddings**. It shows how the same word (specifically the homonym *"bank"*) is mapped to different coordinates in vector space depending on the surrounding context (financial vs. river/geographical).

---

## Theoretical Overview

### Static vs. Contextualized Embeddings
*   **Static Embeddings** (e.g. Word2Vec, GloVe): Map each word in the vocabulary to a single static vector. In this setup, the word *"bank"* has the exact same representation whether it refers to a river bank or a savings bank.
*   **Contextualized Embeddings** (e.g. BERT, GPT, custom Transformers): Map each word to a vector that is computed dynamically using the entire sequence. The word *"bank"* is contextualized by its neighboring tokens, mapping to different vectors depending on whether it appears with *"wealth/money"* or *"river/water"*.

### Transformer Encoder Architecture
The model processes a sequence of tokens in parallel, using self-attention to share information:
1. **Positional Embedding**: Adds token position information to token embeddings (since self-attention has no inherent concept of order).
2. **Multi-Head Self-Attention**: Computes query-key-value matches across multiple heads, allowing each token to attend to all other tokens.
3. **Layer Normalization & Residual Connections**: Applied twice (once after self-attention, and once after the FFN) to stabilize training.
4. **Feed-Forward Network (FFN)**: Appled to each token position independently to learn non-linear feature representations.

```
       [ Contextualized Token Embeddings ]
                       ^
                       |
             [ Layer Normalization ]
                       ^
     (Residual) +------+------+
                |             |
            [ FFN ]           |
                |             |
             [ Layer Normalization ]
                       ^
     (Residual) +------+------+
                |             |
      [ Multi-Head Attention ]|
                |             |
       [ Positional Embeddings ]
                       ^
                       |
               [ Input Tokens ]
```

---

## Homonym Context-Shift Task
To force the model to learn context-dependent features:
*   We train the Transformer on a binary sentiment task where the homonym *"bank"* has two distinct meanings:
    *   **Financial bank** sentences are labeled positive (e.g. *"the bank of money is secure and good"*).
    *   **River bank** sentences are labeled negative (e.g. *"the bank of the river is dirty and cold"*).
*   During backpropagation, the model must differentiate the word *"bank"* by its context to classify the sentences correctly.
*   We extract the final outputs of the Transformer Encoder layer and project them to 2D using Principal Component Analysis (via SVD).
*   The resulting plot `transformer_embeddings_results.png` maps *"bank"* in the financial sentence close to *"money/wealth"*, and *"bank"* in the river sentence close to *"river/wet"*.

---

## How to Run

### 1. Execute the Pipeline
Run the script to train the model, extract embeddings, and generate the plots:
```powershell
python main.py
```

### 2. Output
*   **Console Logs**: Prints validation metrics and cosine similarity values between contextualized bank vectors.
*   **Results Panel (`transformer_embeddings_results.png`)**: A high-resolution figure presenting:
    *   Loss and Sentiment Classification Accuracy curves.
    *   A 2D scatter plot demonstrating the semantic separation of the contextualized embeddings.

![Transformer Embeddings results](transformer_embeddings_results.png)
