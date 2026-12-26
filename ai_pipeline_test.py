import json
import joblib
import numpy as np
import onnxruntime as ort

folder = "ai_models"

with open(f"{folder}/feature_columns.json") as f:
    feature_columns = json.load(f)

scaler = joblib.load(f"{folder}/scaler.pkl")

encoder = ort.InferenceSession(
    f"{folder}/sae_encoder.onnx",
    providers=["CPUExecutionProvider"]
)

classifier = ort.InferenceSession(
    f"{folder}/sae_cnn_lstm.onnx",
    providers=["CPUExecutionProvider"]
)

assert len(feature_columns) == 65
assert scaler.n_features_in_ == 65

raw_sample = scaler.mean_.reshape(1, 65)
scaled = scaler.transform(raw_sample).astype(np.float32)

encoded = encoder.run(
    None,
    {encoder.get_inputs()[0].name: scaled}
)[0]

cnn_input = encoded.reshape(1, 32, 1)

probability = classifier.run(
    None,
    {classifier.get_inputs()[0].name: cnn_input}
)[0]

print("FEATURES:", len(feature_columns))
print("SCALED:", scaled.shape)
print("SAE OUTPUT:", encoded.shape)
print("CNN-LSTM INPUT:", cnn_input.shape)
print("PREDICTION:", probability.shape)
print("PROBABILITY:", float(probability[0][0]))
print("PIPELINE EXECUTION: PASSED")
print("TEST TYPE: SMOKE TEST, NOT LIVE TRAFFIC DETECTION")
