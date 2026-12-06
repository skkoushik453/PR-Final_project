# Name: Sri Krishna Koushik Komanduru
# Date: November 30, 2026
# Final Project: Full Pipeline
import os
import sys
import subprocess

# steps
SRC = os.path.dirname(os.path.abspath(__file__))
steps = ["evaluate.py", "match.py", "analysis.py", "restore.py"]
if "--extract" in sys.argv or not os.path.exists(os.path.join(SRC, "output", "faces.csv")):
    steps.insert(0, "extract_faces.py")

# run
for step in steps:
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(SRC, step)], check=True, cwd=SRC)
print("\nDone. Start the demo with: streamlit run app.py")
