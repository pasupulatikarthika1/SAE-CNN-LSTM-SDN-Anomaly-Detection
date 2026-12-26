import numpy as np
import pandas as pd
import onnxruntime as ort
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import time

X = np.load("test_data/X_test_scaled.npy").astype(np.float32)
y_df = pd.read_csv("test_data/y_test.csv")

y = y_df["Class"].map({"Benign": 0, "Attack": 1}).to_numpy()

assert X.shape == (86275, 65), X.shape
assert not pd.isna(y).any(), "Unknown labels found"

encoder = ort.InferenceSession(
    "ai_models/sae_encoder.onnx",
    providers=["CPUExecutionProvider"]
)
classifier = ort.InferenceSession(
    "ai_models/sae_cnn_lstm.onnx",
    providers=["CPUExecutionProvider"]
)

start = time.time()

encoded = encoder.run(
    None, {encoder.get_inputs()[0].name: X}
)[0]

cnn_input = encoded.reshape(-1, 32, 1)

probabilities = classifier.run(
    None, {classifier.get_inputs()[0].name: cnn_input}
)[0].flatten()

predictions = (probabilities < 0.5).astype(int)

elapsed = time.time() - start

cm = confusion_matrix(y, predictions, labels=[1, 0])
tn, fp, fn, tp = cm.ravel()

print("\n========== HELD-OUT ONNX EVALUATION ==========")
print("Samples:", len(y))
print("Features:", X.shape[1])
print("SAE output:", encoded.shape)
print("CNN-LSTM input:", cnn_input.shape)
print("Accuracy:", round(accuracy_score(y, predictions), 6))
print("Precision:", round(precision_score(y, predictions), 6))
print("Recall:", round(recall_score(y, predictions), 6))
print("F1-score:", round(f1_score(y, predictions), 6))
print("False Positive Rate:", round(fp / (fp + tn), 6))
print("\nConfusion matrix [Attack, Benign]:")
print(cm)
print("\nClassification report:")
print(classification_report(
    y, predictions, target_names=["Benign", "Attack"]
))
print("Inference time (seconds):", round(elapsed, 3))
print("Inference throughput (samples/sec):", round(len(y)/elapsed, 2))
print("Threshold: 0.5")
print("TEST TYPE: OFFLINE HELD-OUT DATA, NOT LIVE TRAFFIC")
print("==============================================")

with open("results/onnx_heldout_evaluation.txt", "w") as f:
    f.write("Samples: %d\n" % len(y))
    f.write("Accuracy: %.6f\n" % accuracy_score(y, predictions))
    f.write("Precision: %.6f\n" % precision_score(y, predictions))
    f.write("Recall: %.6f\n" % recall_score(y, predictions))
    f.write("F1: %.6f\n" % f1_score(y, predictions))
    f.write("FPR: %.6f\n" % (fp / (fp + tn)))
    f.write("Confusion matrix:\n%s\n" % cm)
    f.write("Inference time: %.3f seconds\n" % elapsed)

np.save("results/heldout_predictions.npy", predictions)
print("\nResults saved in results/")
