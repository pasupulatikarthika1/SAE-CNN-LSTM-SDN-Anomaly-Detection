import json
import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort

FEATURES_FILE = "ai_models/feature_columns.json"
SCALER_FILE = "ai_models/scaler.pkl"
ENCODER_FILE = "ai_models/sae_encoder.onnx"
CLASSIFIER_FILE = "ai_models/sae_cnn_lstm.onnx"

INPUT_FILE = "results/mininet_syn_burst_mapped.csv"
METADATA_FILE = "results/mininet_syn_burst_metadata.csv"

OUTPUT_FILE = "results/mininet_syn_burst_prediction.txt"
DECISION_FILE = "results/mitigation_decision.json"

# 1. Load model feature order
with open(FEATURES_FILE) as f:
    feature_columns = json.load(f)

# 2. Load extracted features and flow metadata
df = pd.read_csv(INPUT_FILE)
metadata = pd.read_csv(METADATA_FILE)

if len(df) != len(metadata):
    raise ValueError("Feature and metadata row counts do not match")

required_metadata = [
    "src_ip", "dst_ip", "src_port", "dst_port", "protocol"
]

if not all(c in metadata.columns for c in required_metadata):
    raise ValueError("Required flow metadata fields are missing")

missing = [c for c in feature_columns if c not in df.columns]
if missing:
    raise ValueError(f"Missing model features: {missing}")

X = df[feature_columns].to_numpy(dtype=np.float32)

if X.ndim != 2 or X.shape[1] != 65:
    raise ValueError(f"Unexpected input shape: {X.shape}")

if not np.isfinite(X).all():
    raise ValueError("Input contains NaN or infinite values")

# 3. Scale features using the original training scaler
scaler = joblib.load(SCALER_FILE)
X_scaled = scaler.transform(df[feature_columns]).astype(np.float32)

# 4. Sparse autoencoder encoding
encoder = ort.InferenceSession(
    ENCODER_FILE,
    providers=["CPUExecutionProvider"]
)
encoder_input = encoder.get_inputs()[0].name
encoded = encoder.run(None, {encoder_input: X_scaled})[0]

if encoded.shape[1] != 32:
    raise ValueError(f"Unexpected SAE output shape: {encoded.shape}")

# 5. CNN-LSTM classification
cnn_input = encoded.reshape(-1, 32, 1)

classifier = ort.InferenceSession(
    CLASSIFIER_FILE,
    providers=["CPUExecutionProvider"]
)
classifier_input = classifier.get_inputs()[0].name

probabilities = classifier.run(
    None, {classifier_input: cnn_input}
)[0].flatten()

if len(probabilities) != len(metadata):
    raise ValueError("Prediction and metadata counts do not match")

# Model output is probability of BENIGN
predictions = np.where(
    probabilities >= 0.5, "BENIGN", "ATTACK"
)

# 6. Save detailed inference report
lines = [
    "========== FLOW INFERENCE RESULTS ==========",
    f"Flows processed: {len(df)}",
    f"Input features: {X.shape}",
    f"Scaled features: {X_scaled.shape}",
    f"SAE encoded shape: {encoded.shape}",
    f"CNN-LSTM input shape: {cnn_input.shape}",
    "--------------------------------------------",
]

flow_results = []

for i, (probability, prediction) in enumerate(
    zip(probabilities, predictions)
):
    meta = metadata.iloc[i]

    result = {
        "flow_index": i + 1,
        "src_ip": str(meta["src_ip"]),
        "dst_ip": str(meta["dst_ip"]),
        "src_port": int(meta["src_port"]),
        "dst_port": int(meta["dst_port"]),
        "protocol": int(meta["protocol"]),
        "benign_probability": float(probability),
        "prediction": str(prediction)
    }

    flow_results.append(result)

    lines.extend([
        f"Flow {i + 1}:",
        f"  Source: {result['src_ip']}:{result['src_port']}",
        f"  Destination: {result['dst_ip']}:{result['dst_port']}",
        f"  Protocol: {result['protocol']}",
        f"  Benign probability: {probability:.6f}",
        f"  Prediction: {prediction}",
    ])

lines.append("============================================")

report = "\n".join(lines)
print(report)

with open(OUTPUT_FILE, "w") as f:
    f.write(report + "\n")

# 7. Generate controller decision from the actual model prediction
attacks = [r for r in flow_results if r["prediction"] == "ATTACK"]

if attacks:
    decision = {
        "prediction": "ATTACK",
        "flows_processed": len(flow_results),
        "decision_source": "ONNX model inference",
        "flows": attacks
    }
else:
    decision = {
        "prediction": "BENIGN",
        "flows_processed": len(flow_results),
        "decision_source": "ONNX model inference",
        "flows": flow_results
    }

with open(DECISION_FILE, "w") as f:
    json.dump(decision, f, indent=4)

print(f"\nSaved inference report: {OUTPUT_FILE}")
print(f"Saved controller decision: {DECISION_FILE}")
print("\nCONTROLLER DECISION:")
print(json.dumps(decision, indent=4))
