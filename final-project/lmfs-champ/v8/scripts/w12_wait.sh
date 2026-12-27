set -eu
exec 9>evals/w12/lock
flock -n 9 || exit 1
for ((i=0;i<720;i++)); do
 if [[ -f evals/w10/r64/done && -f evals/w10/r128/done && ! -d /proc/3646810 && ! -d /proc/3664259 && ! -d /proc/3643415 && ! -d /proc/3648011 ]] &&
    ! pgrep -u "$USER" -f '^([^ ]*/)?(bash|python[0-9.]*) .*([/]?w10/|l40_gate1/|sprint_eval.py|arena.py|cast_kl.py)' >/dev/null &&
    [[ $(awk '/MemAvailable/{print $2}' /proc/meminfo) -ge 16777216 ]]; then
   for rank in 64 128; do
    awk '($1+0)>p{p=$1} END{exit !(p>0 && p*1048576<20000000000)}' evals/w10/r$rank/mem
   done
   date
   bash scripts/w12_run.sh mb6101 0 6101 >evals/w12/mb6101.log 2>&1
   echo baseline-complete
   exit 0
 fi
 sleep 30
done
echo wait-expired