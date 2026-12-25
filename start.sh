#!/bin/bash
# Einrichten und einen Auftrag zeichnen: bash start.sh auftraege/probe.json   -> bilder/*.png, messung.txt
set -e; cd "$(dirname "$0")"; A=${1:-auftraege/probe.json}; export KLEIN=${KLEIN:-$HOME/klein4b-int4} THREADS=${THREADS:-$(nproc)}
[ -d "$HOME/venv" ] || python3 -m venv "$HOME/venv"; "$HOME/venv/bin/pip" install -q openvino==2026.5.1 numpy pillow tokenizers huggingface_hub
"$HOME/venv/bin/python" - <<'P'
import os; from huggingface_hub import snapshot_download as s; s("OpenVINO/FLUX.2-klein-4B-int4-ov", local_dir=os.environ["KLEIN"])
P
{ echo "== $(date) $A"; lscpu | grep -E "Model name|^CPU\(s\)|Thread"; free -m | head -2; } >> messung.txt
"$HOME/venv/bin/python" klein.py "$A" nurtext >> messung.txt 2>&1
/usr/bin/env python3 - "$A" >> messung.txt 2>&1 <<'P'
import os, resource, subprocess, sys, time
z = time.time(); r = subprocess.run([os.path.expanduser("~/venv/bin/python"), "klein.py", sys.argv[1]]); print("ganz", round(time.time() - z), "s, Ende", r.returncode, "Spitze", round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6, 1), "GB")
P
tail -n 12 messung.txt
