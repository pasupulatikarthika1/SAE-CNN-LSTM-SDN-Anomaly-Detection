import json
import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort

FEATURES_FILE = "ai_models/feature_columns.json"
SCALER_FILE = "ai_models/scaler.pkl"
ENCODER_FILE = "ai_models/sae_encoder.onnx"
CLASSIFIER_FILE = "ai_models/sae_cnn_lstm.onnx"

INPUT_FILE = "results/mininet_live_mapped.csv"
METADATA_FILE = "results/mininet_live_metadata.csv"
OUTPUT_FILE = "results/mininet_live_prediction.txt"
DECISION_FILE = "results/mitigation_decision.json"

# 1. Load exact training feature order
with open(FEATURES_FILE) as f:
    feature_columns = json.load(f)

# 2. Load model features and matching flow metadata
df = pd.read_csv(INPUT_FILE)
metadata = pd.read_csv(METADATA_FILE)

if len(df) != len(metadata):
    raise ValueError(
        f"Feature/metadata row mismatch: {len(df)} vs {len(metadata)}"
    )

required_metadata = [
    "src_ip", "dst_ip", "src_port", "dst_port", "protocol"
]
missing_metadata = [
    c for c in required_metadata if c not in metadata.columns
]
if missing_metadata:
    raise ValueError(f"Missing metadata fields: {missing_metadata}")

missing = [c for c in feature_columns if c not in df.columns]
if missing:
    raise ValueError(f"Missing model features: {missing}")

# Select only the original 65 features, in training order
X = df[feature_columns].to_numpy(dtype=np.float32)

if X.ndim != 2 or X.shape[1] != 65:
    raise ValueError(f"Unexpected input shape: {X.shape}")

if not np.isfinite(X).all():
    raise ValueError("Input contains NaN or infinite values")

# 3. Apply training scaler
scaler = joblib.load(SCALER_FILE)
X_scaled = scaler.transform(df[feature_columns]).astype(np.float32)

# 4. SAE encoder
encoder = ort.InferenceSession(
    ENCODER_FILE,
    providers=["CPUExecutionProvider"]
)
encoder_input = encoder.get_inputs()[0].name
encoded = encoder.run(None, {encoder_input: X_scaled})[0]

if encoded.shape[1] != 32:
    raise ValueError(f"Unexpected SAE output shape: {encoded.shape}")

# 5. CNN-LSTM classifier
cnn_input = encoded.reshape(-1, 32, 1)

classifier = ort.InferenceSession(
    CLASSIFIER_FILE,
    providers=["CPUExecutionProvider"]
)
classifier_input = classifier.get_inputs()[0].name

benign_probabilities = classifier.run(
    None, {classifier_input: cnn_input}
)[0].flatten()

# Model output is probability of BENIGN
predictions = np.where(
    benign_probabilities >= 0.5, "BENIGN", "ATTACK"
)

# 6. Prepare report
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
    zip(benign_probabilities, predictions)
):
    flow = metadata.iloc[i]

    lines.extend([
        f"Flow {i + 1}:",
        f"  Source: {flow['src_ip']}:{int(flow['src_port'])}",
        f"  Destination: {flow['dst_ip']}:{int(flow['dst_port'])}",
        f"  Protocol: {int(flow['protocol'])}",
        f"  Benign probability: {probability:.6f}",
        f"  Prediction: {prediction}",
    ])

lines.append("============================================")

report = "\n".join(lines)
print(report)

with open(OUTPUT_FILE, "w") as f:
    f.write(report + "\n")

# 7. Create controller decision from the actual model output
attack_indices = np.where(predictions == "ATTACK")[0]

if len(attack_indices) > 0:
    # Current controller accepts one flow decision at a time.
    # Select the first flow classified as ATTACK.
    i = int(attack_indices[0])
    flow = metadata.iloc[i]

    decision = {
        "prediction": "ATTACK",
        "flow_index": i + 1,
        "benign_probability": float(benign_probabilities[i]),
        "src_ip": str(flow["src_ip"]),
        "dst_ip": str(flow["dst_ip"]),
        "src_port": int(flow["src_port"]),
        "dst_port": int(flow["dst_port"]),
        "protocol": int(flow["protocol"]),
        "decision_source": "ONNX model inference"
    }
else:
    # Explicitly overwrite any old decision so a stale manual
    # ATTACK decision is not mistaken for this inference result.
    decision = {
        "prediction": "BENIGN",
        "flows_processed": len(df),
        "decision_source": "ONNX model inference"
    }

with open(DECISION_FILE, "w") as f:
    json.dump(decision, f, indent=4)

print(f"\nSaved report: {OUTPUT_FILE}")
print(f"Saved controller decision: {DECISION_FILE}")
print("\nCONTROLLER DECISION:")
print(json.dumps(decision, indent=4))
