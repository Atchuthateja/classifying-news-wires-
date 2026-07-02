import numpy as np
import matplotlib.pyplot as plt

%matplotlib inline

from tensorflow.keras.datasets import reuters
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation
from tensorflow.keras.preprocessing.text import Tokenizer 
#load a dataset
(XTrain, YTrain),(XTest, YTest) = reuters.load_data(num_words=None, test_split=0.3) 
#Data preprocessing and visualization.
print('YTrain values = ',np.unique(YTrain)) 
print('YTest values = ',np.unique(YTest)) 
unique, counts = np.unique(YTrain, return_counts=True) 
print('YTrain distribution = ',dict(zip(unique, counts))) 
unique, counts = np.unique(YTest, return_counts=True) 
print('YTrain distribution = ',dict(zip(unique, counts))) 
plt.figure(1) 
plt.subplot(121) 
plt.hist(YTrain, bins='auto')
plt.xlabel("Classes") 
plt.ylabel("Number of occurrences") 
plt.title("YTrain data") 
plt.subplot(122) 
plt.hist(YTest, bins='auto') 
plt.xlabel("Classes") 
plt.ylabel("Number of occurrences") 
plt.title("YTest data") 
plt.show() 
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import reuters
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical

# -----------------------------
# Load Reuters Dataset
# -----------------------------
MAX_WORDS = 10000

(XTrain, YTrain), (XTest, YTest) = reuters.load_data(num_words=MAX_WORDS)

print("Training samples:", len(XTrain))
print("Test samples:", len(XTest))

# -----------------------------
# Convert sequences to binary matrix
# -----------------------------
tokenizer = Tokenizer(num_words=MAX_WORDS)

XTrain = tokenizer.sequences_to_matrix(XTrain, mode='binary')
XTest = tokenizer.sequences_to_matrix(XTest, mode='binary')

print("XTrain Shape:", XTrain.shape)

# -----------------------------
# Convert labels to one-hot encoding
# -----------------------------
NUM_CLASSES = int(np.max(YTrain)) + 1

print("Number of classes:", NUM_CLASSES)

YTrain = to_categorical(YTrain, NUM_CLASSES)
YTest = to_categorical(YTest, NUM_CLASSES)

# -----------------------------
# Build Model
# -----------------------------
model = Sequential()

model.add(Input(shape=(MAX_WORDS,)))
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(NUM_CLASSES, activation='softmax'))

# -----------------------------
# Compile Model
# -----------------------------
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# Model Summary
# -----------------------------
model.summary()

# -----------------------------
# Train Model
# -----------------------------
history = model.fit(
    XTrain,
    YTrain,
    epochs=15,
    batch_size=64,
    validation_data=(XTest, YTest),
    verbose=1
)

# -----------------------------
# Evaluate Model
# -----------------------------
scores = model.evaluate(XTest, YTest, verbose=1)

print("Test Loss:", scores[0])
print("Test Accuracy:", scores[1])

# -----------------------------
# Plot Accuracy and Loss
# -----------------------------
plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], marker='o', label='Training Accuracy')
plt.plot(history.history['val_accuracy'], marker='o', label='Validation Accuracy')
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

# Loss
plt.subplot(1,2,2)
plt.plot(history.history['loss'], marker='o', label='Training Loss')
plt.plot(history.history['val_loss'], marker='o', label='Validation Loss')
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
