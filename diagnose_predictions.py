import numpy as np
import pandas as pd
import onnxruntime as ort
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

X = np.load("test_data/X_test_scaled.npy").astype(np.float32)
y_df = pd.read_csv("test_data/y_test.csv")
y = y_df["Class"].map({"Benign": 0, "Attack": 1}).to_numpy()

encoder = ort.InferenceSession("ai_models/sae_encoder.onnx", providers=["CPUExecutionProvider"])
classifier = ort.InferenceSession("ai_models/sae_cnn_lstm.onnx", providers=["CPUExecutionProvider"])

encoded = encoder.run(None, {encoder.get_inputs()[0].name: X})[0]
cnn_input = encoded.reshape(-1, 32, 1)
prob = classifier.run(None, {classifier.get_inputs()[0].name: cnn_input})[0].flatten()

pred_normal = (prob >= 0.5).astype(int)
pred_inverted = (prob < 0.5).astype(int)

print("\nMEAN MODEL OUTPUT BY TRUE CLASS")
print("True Benign:", prob[y == 0].mean())
print("True Attack:", prob[y == 1].mean())

print("\nNORMAL INTERPRETATION (probability >= 0.5 means Attack)")
print("Accuracy:", accuracy_score(y, pred_normal))
print("Precision:", precision_score(y, pred_normal))
print("Recall:", recall_score(y, pred_normal))
print("F1:", f1_score(y, pred_normal))
print("Confusion matrix [Attack, Benign]:")
print(confusion_matrix(y, pred_normal, labels=[1, 0]))

print("\nINVERTED INTERPRETATION (probability < 0.5 means Attack)")
print("Accuracy:", accuracy_score(y, pred_inverted))
print("Precision:", precision_score(y, pred_inverted))
print("Recall:", recall_score(y, pred_inverted))
print("F1:", f1_score(y, pred_inverted))
print("Confusion matrix [Attack, Benign]:")
print(confusion_matrix(y, pred_inverted, labels=[1, 0]))
