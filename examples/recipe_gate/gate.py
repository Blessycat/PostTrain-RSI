"""A trusted gate outside the project. The candidate produces bytes, never a score."""
import json
import subprocess
import sys

source = {"cities": ["北京", "南京", "广州"], "readings": [16, 24, 33]}
encoded = subprocess.check_output([sys.executable, "-B", "encode.py"], input=json.dumps(source).encode())
correct = json.loads(encoded) == source
print("GATE_METRIC", json.dumps({"accepted": correct, "output_bytes": len(encoded)}))
