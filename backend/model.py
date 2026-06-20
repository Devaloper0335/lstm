import numpy as np
import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.text import Tokenizer

# Load dataset
vocab_size = 10000
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)

# Convert back to text (for tokenizer)
word_index = imdb.get_word_index()
reverse_index = {v: k for k, v in word_index.items()}

def decode_review(encoded):
    return " ".join([reverse_index.get(i - 3, "?") for i in encoded])

texts = [decode_review(x) for x in X_train[:5000]]  # use subset for speed

# Tokenizer
tokenizer = Tokenizer(num_words=vocab_size)
tokenizer.fit_on_texts(texts)

# Save tokenizer
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

# Convert text to sequences
X_train = tokenizer.texts_to_sequences(texts)
X_train = pad_sequences(X_train, maxlen=200)

y_train = y_train[:5000]

# Build model
model = Sequential([
    Embedding(vocab_size, 128, input_length=200),
    LSTM(128),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train
model.fit(X_train, y_train, epochs=3, batch_size=64)

# Save model
model.save("lstm_model.h5")

print("Model & tokenizer saved!")