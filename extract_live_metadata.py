import pandas as pd
from scapy.all import rdpcap
from cicflowmeter.flow_session import generate_session_class

PCAP_FILE = "test_data/mininet_live_small.pcap"
OUTPUT_FILE = "results/mininet_live_metadata.csv"

packets = rdpcap(PCAP_FILE)

Session = generate_session_class(
    "flow",
    "results/live_metadata_temp.csv",
    None
)

session = Session()

for packet in packets:
    session.on_packet_received(packet)

metadata = []

for flow in session.flows.values():
    data = flow.get_data()

    metadata.append({
        "src_ip": data["src_ip"],
        "dst_ip": data["dst_ip"],
        "src_port": int(data["src_port"]),
        "dst_port": int(data["dst_port"]),
        "protocol": int(data["protocol"])
    })

df = pd.DataFrame(metadata)
df.to_csv(OUTPUT_FILE, index=False)

print("Metadata saved:", OUTPUT_FILE)
print("Flows:", len(df))
print(df.to_string(index=False))
