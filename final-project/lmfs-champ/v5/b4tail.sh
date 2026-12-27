phase=train
nvidia-smi -i 0,1 --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{print;if ($1 !~ /L40/ || $2+0>40 || $3+0!=0) bad=1}END{if(bad||NR!=2) exit 1}'
echo "training $(date -Is)"
trainer/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 train/train_lora.py --model "$PWD/pilot/merged" --init-adapter-from "$PWD/arc_only/checkpoint-epoch-000001" --data b4/train.jsonl --out b4_run --epochs 2 --lr 3e-5 --grad-accum 8 --save-steps 169 --save-total-limit 1 --task-weights '{"poem":1.5}' >b4_train.log 2>&1
python3 -c 'import json;d=json.load(open("b4_run/report.json"));assert d["step"]==400 and d["epoch"]==2 and len(set(r["after"] for r in d["records"]))==1'
export CUDA_VISIBLE_DEVICES=0
for epoch in 2 1;do
 phase=merge$epoch
 p=b4_run/e$epoch
 mkdir "$p"
 echo "$phase $(date -Is)"
 trainer/bin/python -u train/merge_control.py --base "$PWD/pilot/merged" --adapter "b4_run/checkpoint-epoch-00000$epoch" --out "$p/merged" --report "$p/merge.json" --scale 0.8 >"$p/merge.log" 2>&1
 python3 -c 'import json,sys; j=json.load(open(sys.argv[1])); assert not j["residual_lora"] and j["comparison"]["argmax_rate"]==1' "$p/merge.json"
 phase=eval$epoch
 echo "$phase $(date -Is)"
 PYTHONPATH="$PWD" ../lmfs-champ-v3/.venv-vllm/bin/python eval/eval_dev.py --model "$PWD/$p/merged" --split dev --max-model-len 8192 --concurrency 4 --port 18574 --use-w7c-guards --enable-arc-cpu-solver --out "$p/dev28" >"$p/eval.log" 2>&1
done
phase=done
