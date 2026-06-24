import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import re
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# 1. Custom Trainable Positional Embedding Layer
@tf.keras.utils.register_keras_serializable()
class PositionalEmbedding(layers.Layer):
    def __init__(self, sequence_length, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token_embeddings = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, name="token_emb")
        self.position_embeddings = layers.Embedding(input_dim=sequence_length, output_dim=embed_dim, name="pos_emb")
        self.sequence_length = sequence_length
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

    def call(self, inputs):
        length = tf.shape(inputs)[-1]
        positions = tf.range(start=0, limit=length, delta=1)
        embedded_tokens = self.token_embeddings(inputs)
        embedded_positions = self.position_embeddings(positions)
        return embedded_tokens + embedded_positions

    def get_config(self):
        config = super().get_config()
        config.update({
            "sequence_length": self.sequence_length,
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
        })
        return config

# 2. Custom Transformer Encoder Layer
@tf.keras.utils.register_keras_serializable()
class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, dense_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim, name="self_attn")
        self.dense_proj = tf.keras.Sequential([
            layers.Dense(dense_dim, activation="relu", name="ffn_dense_1"),
            layers.Dense(embed_dim, name="ffn_dense_2"),
        ], name="ffn")
        self.layernorm_1 = layers.LayerNormalization(name="ln_1")
        self.layernorm_2 = layers.LayerNormalization(name="ln_2")
        self.embed_dim = embed_dim
        self.dense_dim = dense_dim
        self.num_heads = num_heads

    def call(self, inputs):
        # Self-Attention query, key, value are all the same inputs
        attention_output = self.attention(query=inputs, value=inputs, key=inputs)
        # Residual Connection 1 + LayerNorm
        proj_input = self.layernorm_1(inputs + attention_output)
        # Feed-Forward Network
        proj_output = self.dense_proj(proj_input)
        # Residual Connection 2 + LayerNorm
        return self.layernorm_2(proj_input + proj_output)

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "dense_dim": self.dense_dim,
            "num_heads": self.num_heads,
        })
        return config

# 3. Contextualized Homonym Dataset Setup
def get_dataset():
    """Generates positive (financial bank) and negative (river bank) sentence context pairs."""
    pos_sentences = [
        "this movie is great and awesome",
        "the acting was excellent and beautiful",
        "i loved the story and plot",
        "an amazing film with wonderful scenes",
        "the bank of money is secure and good",
        "we deposited wealth in the safe bank",
        "this bank stores cash and gold safely",
        "money and wealth are kept in the bank",
        "a secure bank provides financial services",
        "deposit your money in the good bank"
    ]
    neg_sentences = [
        "this movie is bad and terrible",
        "the acting was awful and boring",
        "i hated the waste of time",
        "worst director and poor story lines",
        "the bank of the river is dirty and cold",
        "he fell in the wet river bank",
        "the muddy river bank was very cold",
        "we stood on the wet bank near water",
        "dirty water flowed past the river bank",
        "the river bank was cold and muddy"
    ]
    
    sentences = pos_sentences + neg_sentences
    labels = [1] * len(pos_sentences) + [0] * len(neg_sentences)
    return sentences, np.array(labels, dtype=np.float32)

def clean_and_tokenize(sentence):
    """Tokenizes text cleanly."""
    return re.sub(r'[^\w\s]', '', sentence.lower()).split()

def main():
    print("====================================================")
    print("Project 39: Transformer Encoder for Text Embeddings")
    print("Goal: Build custom Transformer Encoder to learn contextual word vectors")
    print("====================================================\n")

    # 1. Prepare Dataset
    sentences, labels = get_dataset()
    print(f"Loaded {len(sentences)} training sentences.")

    # Vocabulary builder
    word_vocab = {"<pad>": 0, "<unk>": 1}
    for s in sentences:
        for word in clean_and_tokenize(s):
            if word not in word_vocab:
                word_vocab[word] = len(word_vocab)
                
    vocab_size = len(word_vocab)
    print(f"Vocabulary Size: {vocab_size} unique words.")
    
    word_to_id = word_vocab
    id_to_word = {i: w for w, i in word_vocab.items()}

    # Set padding maxlen
    maxlen = 8
    print(f"Padding sequences to maxlen = {maxlen}...")

    # Tokenize and pad training inputs
    X_train = np.zeros((len(sentences), maxlen), dtype=np.int32)
    for idx, s in enumerate(sentences):
        tokens = clean_and_tokenize(s)
        for t, token in enumerate(tokens):
            if t < maxlen:
                X_train[idx, t] = word_to_id.get(token, 1) # default to <unk>

    # 2. Build Model
    print("\nBuilding Classification Model with Transformer Encoder...")
    embed_dim = 32
    dense_dim = 64
    num_heads = 2

    inputs = layers.Input(shape=(maxlen,), name="inputs")
    x = PositionalEmbedding(sequence_length=maxlen, vocab_size=vocab_size, embed_dim=embed_dim, name="positional_emb")(inputs)
    x = TransformerEncoder(embed_dim=embed_dim, dense_dim=dense_dim, num_heads=num_heads, name="transformer_encoder")(x)
    gap_output = layers.GlobalAveragePooling1D(name="gap")(x)
    dense_proj = layers.Dense(16, activation="relu", name="dense_proj")(gap_output)
    predictions = layers.Dense(1, activation="sigmoid", name="predictions")(dense_proj)
    
    model = tf.keras.Model(inputs=inputs, outputs=predictions)

    model.summary()

    # 3. Compile and Train
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.005),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    epochs = 120
    batch_size = 8
    print(f"\nTraining model (Epochs: {epochs}, Batch Size: {batch_size})...")
    history = model.fit(
        X_train, labels,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )

    # 4. Extract Contextualized Word Embeddings
    print("\nExtracting contextualized token embeddings from Transformer output...")
    # Build auxiliary model mapping inputs to the output of the TransformerEncoder layer
    transformer_extractor = tf.keras.Model(
        inputs=model.input,
        outputs=model.get_layer("transformer_encoder").output
    )

    # Test cases containing the word 'bank' in different contexts
    # Ensure they are padded to maxlen=8
    sent_fin = ["the", "bank", "of", "money", "is", "secure", "<pad>", "<pad>"]
    sent_riv = ["the", "bank", "of", "the", "river", "is", "<pad>", "<pad>"]
    sent_wea = ["we", "deposited", "wealth", "in", "the", "safe", "bank", "<pad>"]
    sent_wet = ["he", "fell", "in", "the", "wet", "river", "bank", "<pad>"]

    def encode_test_sentence(word_list):
        return np.array([[word_to_id.get(w, 1) for w in word_list]], dtype=np.int32)

    # Extract hidden vectors shape (1, 8, 32)
    fin_emb = transformer_extractor.predict(encode_test_sentence(sent_fin), verbose=0)[0]
    riv_emb = transformer_extractor.predict(encode_test_sentence(sent_riv), verbose=0)[0]
    wea_emb = transformer_extractor.predict(encode_test_sentence(sent_wea), verbose=0)[0]
    wet_emb = transformer_extractor.predict(encode_test_sentence(sent_wet), verbose=0)[0]

    # Select specific target word embeddings
    # "bank" is at index 1 in sent_fin and sent_riv, and index 6 in sent_wea and sent_wet
    vec_bank_fin = fin_emb[1]
    vec_bank_riv = riv_emb[1]
    
    # Context-defining helper words
    vec_money  = fin_emb[3]  # "money" at index 3 in sent_fin
    vec_wealth = wea_emb[2]  # "wealth" at index 2 in sent_wea
    vec_river  = riv_emb[4]  # "river" at index 4 in sent_riv
    vec_wet    = wet_emb[4]  # "wet" at index 4 in sent_wet

    # Calculate Cosine Similarities to verify vector shifts
    def cosine_similarity(v1, v2):
        return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

    sim_bank_fin_money = cosine_similarity(vec_bank_fin, vec_money)
    sim_bank_riv_river = cosine_similarity(vec_bank_riv, vec_river)
    sim_banks_cross    = cosine_similarity(vec_bank_fin, vec_bank_riv)

    print("\nCosine Similarity Analysis:")
    print(f"Similarity: bank (financial) vs money:  {sim_bank_fin_money:.4f}")
    print(f"Similarity: bank (river)     vs river:  {sim_bank_riv_river:.4f}")
    print(f"Similarity: bank (financial) vs bank (river): {sim_banks_cross:.4f}")

    # 5. PCA via SVD to project the 32-D vectors onto 2D space
    vectors = np.array([vec_bank_fin, vec_bank_riv, vec_money, vec_wealth, vec_river, vec_wet])
    labels_plot = ["bank (financial)", "bank (river)", "money", "wealth", "river", "wet"]
    
    # Center vectors
    centered_vectors = vectors - np.mean(vectors, axis=0)
    # Singular Value Decomposition
    U, S, Vt = np.linalg.svd(centered_vectors)
    coords_2d = U[:, :2] * S[:2]

    # 6. Save Plot containing curves and 2D projection scatter map
    print("\nGenerating metrics and embeddings scatter plot panel...")
    fig = plt.figure(figsize=(15, 6))
    
    # GridSpec: Row 0 has metrics, Row 1 has the scatter projection map
    gs = fig.add_gridspec(1, 3)
    
    # Loss Curve
    ax_loss = fig.add_subplot(gs[0])
    ax_loss.plot(history.history['loss'], label='Train Loss', color='#8e44ad', linewidth=2)
    ax_loss.set_title("Binary Crossentropy Loss", fontsize=11, fontweight="bold", pad=10)
    ax_loss.set_xlabel("Epochs")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)
    
    # Accuracy Curve
    ax_acc = fig.add_subplot(gs[1])
    ax_acc.plot(history.history['accuracy'], label='Train Acc', color='#2ecc71', linewidth=2)
    ax_acc.set_title("Classification Accuracy", fontsize=11, fontweight="bold", pad=10)
    ax_acc.set_xlabel("Epochs")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.legend()
    ax_acc.grid(True, alpha=0.3)

    # 2D PCA Embeddings Scatter map
    ax_proj = fig.add_subplot(gs[2])
    
    colors = ["#2980b9", "#d35400", "#3498db", "#5dade2", "#e67e22", "#f39c12"]
    
    for i in range(len(labels_plot)):
        x, y = coords_2d[i]
        lbl = labels_plot[i]
        col = colors[i]
        
        # Plot point
        ax_proj.scatter(x, y, color=col, s=150, edgecolors='k', zorder=3)
        # Label point
        ax_proj.text(x + 0.05, y + 0.05, lbl, fontsize=9.5, fontweight="bold", alpha=0.85)

    # Draw an arrow showing the context shift of the word "bank"
    ax_proj.annotate(
        "", 
        xy=(coords_2d[1, 0], coords_2d[1, 1]), # bank (river)
        xytext=(coords_2d[0, 0], coords_2d[0, 1]), # bank (financial)
        arrowprops=dict(arrowstyle="<->", color="#2c3e50", lw=2, ls="--", connectionstyle="arc3,rad=.2")
    )
    # Add text label above arrow
    ax_proj.text((coords_2d[0, 0] + coords_2d[1, 0])/2 - 0.2, (coords_2d[0, 1] + coords_2d[1, 1])/2 + 0.1, 
                 "Context Shift", fontsize=9, fontstyle="italic", fontweight="semibold")

    ax_proj.set_title("2D Projection of Contextualized Embeddings", fontsize=11, fontweight="bold", pad=10)
    ax_proj.set_xlabel("PC 1")
    ax_proj.set_ylabel("PC 2")
    ax_proj.grid(True, alpha=0.25)

    plt.tight_layout()
    output_filename = "transformer_embeddings_results.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"\nSuccess! Results panel saved as '{output_filename}'.")
    print("====================================================")

if __name__ == "__main__":
    main()
