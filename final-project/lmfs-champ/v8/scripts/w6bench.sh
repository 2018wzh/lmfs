set -eu
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export TRIAL=$1
mkdir -p runs/$1
date +%s.%N >runs/$1/start
for gpu in 0 1; do
 mode=$2; py=../lmfs-v5/trainer/bin/python
 lib=$PWD/../lmfs-v5/training_lib:$PWD/../lmfs-v5/deps
 if [[ $gpu == 0 && $mode == B ]]; then mode=serve; lib=; py=../lmfs-champ-v3/.venv-vllm/bin/python; fi
 CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$lib timeout -k 3 "$3" "$py" -Bu scripts/mopd_engine.py $mode $gpu >runs/$1/$gpu.log 2>&1 &
done
wait
