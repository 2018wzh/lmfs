set -eu
umask 077
source activate_v8.sh
export NO_PROXY=127.0.0.1 no_proxy=127.0.0.1
while ! grep -q SUCCESS w82/status2; do
 kill -0 1928937 || exit 1
 sleep 3
done
date +%s
python -u reports/w66/cancel.py
python -u w82/arena.py
python -u reports/w66/cancel.py
date +%s
echo LIVE_COMPLETE
