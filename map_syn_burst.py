import json
import numpy as np
import pandas as pd
from scapy.all import rdpcap
from cicflowmeter.flow_session import generate_session_class

with open("ai_models/feature_columns.json") as f:
    model_columns = json.load(f)

mapping = {
    "Protocol": "protocol",
    "Flow Duration": "flow_duration",
    "Total Fwd Packets": "tot_fwd_pkts",
    "Total Backward Packets": "tot_bwd_pkts",
    "Fwd Packets Length Total": "totlen_fwd_pkts",
    "Bwd Packets Length Total": "totlen_bwd_pkts",
    "Fwd Packet Length Max": "fwd_pkt_len_max",
    "Fwd Packet Length Min": "fwd_pkt_len_min",
    "Fwd Packet Length Mean": "fwd_pkt_len_mean",
    "Fwd Packet Length Std": "fwd_pkt_len_std",
    "Bwd Packet Length Max": "bwd_pkt_len_max",
    "Bwd Packet Length Min": "bwd_pkt_len_min",
    "Bwd Packet Length Mean": "bwd_pkt_len_mean",
    "Bwd Packet Length Std": "bwd_pkt_len_std",
    "Flow Bytes/s": "flow_byts_s",
    "Flow Packets/s": "flow_pkts_s",
    "Flow IAT Mean": "flow_iat_mean",
    "Flow IAT Std": "flow_iat_std",
    "Flow IAT Max": "flow_iat_max",
    "Flow IAT Min": "flow_iat_min",
    "Fwd IAT Total": "fwd_iat_tot",
    "Fwd IAT Mean": "fwd_iat_mean",
    "Fwd IAT Std": "fwd_iat_std",
    "Fwd IAT Max": "fwd_iat_max",
    "Fwd IAT Min": "fwd_iat_min",
    "Bwd IAT Total": "bwd_iat_tot",
    "Bwd IAT Mean": "bwd_iat_mean",
    "Bwd IAT Std": "bwd_iat_std",
    "Bwd IAT Max": "bwd_iat_max",
    "Bwd IAT Min": "bwd_iat_min",
    "Fwd PSH Flags": "fwd_psh_flags",
    "Fwd Header Length": "fwd_header_len",
    "Bwd Header Length": "bwd_header_len",
    "Fwd Packets/s": "fwd_pkts_s",
    "Bwd Packets/s": "bwd_pkts_s",
    "Packet Length Min": "pkt_len_min",
    "Packet Length Max": "pkt_len_max",
    "Packet Length Mean": "pkt_len_mean",
    "Packet Length Std": "pkt_len_std",
    "Packet Length Variance": "pkt_len_var",
    "SYN Flag Count": "syn_flag_cnt",
    "RST Flag Count": "rst_flag_cnt",
    "ACK Flag Count": "ack_flag_cnt",
    "URG Flag Count": "urg_flag_cnt",
    "CWE Flag Count": "cwe_flag_count",
    "Down/Up Ratio": "down_up_ratio",
    "Avg Packet Size": "pkt_size_avg",
    "Avg Fwd Segment Size": "fwd_seg_size_avg",
    "Avg Bwd Segment Size": "bwd_seg_size_avg",
    "Subflow Fwd Packets": "subflow_fwd_pkts",
    "Subflow Fwd Bytes": "subflow_fwd_byts",
    "Subflow Bwd Packets": "subflow_bwd_pkts",
    "Subflow Bwd Bytes": "subflow_bwd_byts",
    "Init Fwd Win Bytes": "init_fwd_win_byts",
    "Init Bwd Win Bytes": "init_bwd_win_byts",
    "Fwd Act Data Packets": "fwd_act_data_pkts",
    "Fwd Seg Size Min": "fwd_seg_size_min",
    "Active Mean": "active_mean",
    "Active Std": "active_std",
    "Active Max": "active_max",
    "Active Min": "active_min",
    "Idle Mean": "idle_mean",
    "Idle Std": "idle_std",
    "Idle Max": "idle_max",
    "Idle Min": "idle_min",
}

missing = [name for name in model_columns if name not in mapping]

if missing:
    raise SystemExit(f"Missing mappings: {missing}")

packets = rdpcap("test_data/mininet_syn_burst.pcap")

Session = generate_session_class(
    "flow",
    "results/live_temp.csv",
    None
)

session = Session()

for packet in packets:
    session.on_packet_received(packet)

if not session.flows:
    raise SystemExit("No flows were extracted.")

rows = []

for flow in session.flows.values():
    extracted = flow.get_data()
    row = {name: extracted[source] for name, source in mapping.items()}
    # Match binary TCP flag features in the training dataset.
    for feature in [
        "Fwd PSH Flags",
        "SYN Flag Count",
        "RST Flag Count",
        "ACK Flag Count",
        "URG Flag Count",
        "CWE Flag Count",
    ]:
        row[feature] = int(bool(row[feature]))

    rows.append(row)

df = pd.DataFrame(rows, columns=model_columns)

values = df.to_numpy(dtype=np.float64)

print("Training features:", len(model_columns))
print("Mapped features:", len(mapping))
print("Extracted flows:", len(df))
print("Missing values:", int(df.isna().sum().sum()))
print("Non-finite values:", int((~np.isfinite(values)).sum()))

print("\nMAPPED FEATURES IN TRAINING ORDER:")
for i, name in enumerate(model_columns, 1):
    print(f"{i:02d}. {name} = {df.iloc[0][name]}")

df.to_csv("results/mininet_syn_burst_mapped.csv", index=False)
print("\nSaved: results/mininet_syn_burst_mapped.csv")
