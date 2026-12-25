#!/bin/sh
# Usage: sh env_report.sh | tee env_report.txt
REPO=${1:-/home/root/sl2610-examples}
NPU=/sys/class/devfreq/f7600000.synpu

row() { printf '%-13s %s\n' "$1" "${2:-?}"; }

row date         "$(date '+%Y-%m-%d %H:%M')"
row sdk          "$(cat /etc/astra_version 2>/dev/null)"
row kernel       "$(uname -r)"
row python       "$(python3 --version 2>&1)"
row home         "$(df -h /home/root | awk 'NR==2 {print $4 " free / " $2}')"
row examples     "$(git -C "$REPO" log -1 --format='%h %ad' --date=short 2>/dev/null)"
row torq-runtime "$("$REPO/.venv/bin/pip" show torq-runtime 2>/dev/null | awk '/^Version/ {print $2}')"
row npu-governor "$(cat $NPU/governor 2>/dev/null)"
row npu-max-freq "$(cat $NPU/max_freq 2>/dev/null)"
