#!/usr/bin/env bash
# Phase 4 temporary model fetch. Model cache lives in /dev/shm, not in the repo.
set -uo pipefail
REPO=/root/resp_evidence_agent_20261103_01
DIR=${1:-/dev/shm/qwen3_14b_awq_phase4_20261211}
MANIFEST="$REPO/05_backbone/model_download_manifest_Qwen3-14B-AWQ_20261103_01.json"
BASE="https://www.modelscope.cn/api/v1/models/Qwen/Qwen3-14B-AWQ/repo?Revision=master&FilePath="
LOG_DIR="$REPO/outputs/jbi_posthoc/qwen3_14b_thinking_formal/prep"
mkdir -p "$DIR" "$LOG_DIR"
LOG="$LOG_DIR/download.log"
SENT="$LOG_DIR/DOWNLOAD_SENTINEL.txt"
exec >>"$LOG" 2>&1
echo "START $(date -Is) DIR=$DIR"

python3 - "$MANIFEST" > "$DIR/.filelist" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))
for f in m['files']:
    print(f"{f['path']}\t{f['size']}")
PY

fail=0
while IFS=$'\t' read -r f want; do
  have=$(stat -c%s "$DIR/$f" 2>/dev/null || echo 0)
  if [ "$have" = "$want" ]; then
    echo "SKIP $f size=$have"
    continue
  fi
  if [ "$have" -gt "$want" ] 2>/dev/null; then
    echo "RESET oversized $f have=$have want=$want"
    rm -f "$DIR/$f"
    have=0
  fi
  echo "GET $f want=$want have=$have $(date -Is)"
  curl -L --fail --retry 5 --retry-delay 5 -C - -o "$DIR/$f" "${BASE}${f}" \
    || { echo "FAIL $f"; fail=1; break; }
  have=$(stat -c%s "$DIR/$f" 2>/dev/null || echo 0)
  if [ "$have" != "$want" ]; then
    echo "SIZE_MISMATCH $f have=$have want=$want"
    fail=1
    break
  fi
  echo "DONE $f size=$have $(date -Is)"
done < "$DIR/.filelist"

if [ "$fail" -eq 0 ]; then
  echo "VERIFY $(date -Is)"
  python3 - "$DIR" "$MANIFEST" <<'PY'
import hashlib,json,os,sys
d,m=sys.argv[1],json.load(open(sys.argv[2]))
lines=[]
for f in m['files']:
    p=os.path.join(d,f['path'])
    h=hashlib.sha256()
    with open(p,'rb') as s:
        for b in iter(lambda:s.read(1<<20),b''): h.update(b)
    got=os.path.getsize(p)
    print(f"{f['path']}\t{got}\t{h.hexdigest()}")
    assert got==f['size'], (f['path'],got,f['size'])
    lines.append(f"{h.hexdigest()}  {f['path']}")
open(os.path.join(d,'SHA256SUMS_phase4.txt'),'w').write('\n'.join(lines)+'\n')
PY
  rc=$?
  echo "VERIFY_RC=$rc"
else
  rc=2
fi
echo "$(date -Is) rc=$rc" > "$SENT"
echo "FINISH $(date -Is) rc=$rc"
exit $rc
