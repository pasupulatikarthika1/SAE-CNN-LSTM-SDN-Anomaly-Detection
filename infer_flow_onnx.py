import json
import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort

# Files
FEATURES_FILE = "ai_models/feature_columns.json"
SCALER_FILE = "ai_models/scaler.pkl"
ENCODER_FILE = "ai_models/sae_encoder.onnx"
CLASSIFIER_FILE = "ai_models/sae_cnn_lstm.onnx"
INPUT_FILE = "results/cicflow_smoke_mapped.csv"
OUTPUT_FILE = "results/live_flow_prediction.txt"

# 1. Load the exact training feature order
with open(FEATURES_FILE) as f:
    feature_columns = json.load(f)

# 2. Load one or more extracted flows
df = pd.read_csv(INPUT_FILE)

missing = [c for c in feature_columns if c not in df.columns]
if missing:
    raise ValueError(f"Missing model features: {missing}")

# Explicitly select features in training order
X = df[feature_columns].to_numpy(dtype=np.float32)

if X.ndim != 2 or X.shape[1] != 65:
    raise ValueError(f"Unexpected input shape: {X.shape}")

if not np.isfinite(X).all():
    raise ValueError("Input contains NaN or infinite values")

# 3. Apply the scaler fitted during training
scaler = joblib.load(SCALER_FILE)
X_scaled = scaler.transform(df[feature_columns]).astype(np.float32)

# 4. Run the sparse autoencoder encoder
encoder = ort.InferenceSession(
    ENCODER_FILE,
    providers=["CPUExecutionProvider"]
)
encoder_input = encoder.get_inputs()[0].name
encoded = encoder.run(None, {encoder_input: X_scaled})[0]

if encoded.shape[1] != 32:
    raise ValueError(f"Unexpected SAE output shape: {encoded.shape}")

# 5. Run CNN-LSTM classifier
cnn_input = encoded.reshape(-1, 32, 1)

classifier = ort.InferenceSession(
    CLASSIFIER_FILE,
    providers=["CPUExecutionProvider"]
)
classifier_input = classifier.get_inputs()[0].name
probabilities = classifier.run(
    None, {classifier_input: cnn_input}
)[0].flatten()

# Model output is probability of BENIGN
predictions = np.where(probabilities >= 0.5, "BENIGN", "ATTACK")

# 6. Display and save results
lines = [
    "========== FLOW INFERENCE RESULTS ==========",
    f"Flows processed: {len(df)}",
    f"Input features: {X.shape}",
    f"Scaled features: {X_scaled.shape}",
    f"SAE encoded shape: {encoded.shape}",
    f"CNN-LSTM input shape: {cnn_input.shape}",
    "--------------------------------------------",
]

for i, (probability, prediction) in enumerate(
    zip(probabilities, predictions), start=1
):
    lines.extend([
        f"Flow {i}:",
        f"  Benign probability: {probability:.6f}",
        f"  Prediction: {prediction}",
    ])

lines.append("============================================")

report = "\n".join(lines)
print(report)

with open(OUTPUT_FILE, "w") as f:
    f.write(report + "\n")

print(f"\nSaved results to: {OUTPUT_FILE}")
