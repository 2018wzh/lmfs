set -eu
export CUDA_VISIBLE_DEVICES=1 RT=runtime_w50 RANK=32 V9_DEFAULT=1
export V9_ARC_STAGGER=0 V9_CAST_PAIRWISE=0 V9_CODE_DOCTEST=0 V9_RIDDLE_COT=0 V9_PIC_LEN_CHECK=0 V9_POEM_REV_ANCHOR=0 V9_MATH_CALC_RETRY=0
sed -e 's@evals/w46@evals/w50@g' -e 's@adapter=self.routes.get@adapter=.*self.routes.get@' w46/gate.sh >evals/w50/gate.sh
for ONLY in "$@"; do
 export ONLY
 case $ONLY in
 cast) flag=CAST_CROSS_ENS; map='{"cast":"cast-v8","picture":"cast-b02"}';;
 arc) flag=ARC_CROSS_BUDGET; map='{"arc":"arc-v9"}';;
 math) flag=MATH_HIGH_BUDGET; map='{}';;
 code) flag=CODE_HIGH_BUDGET; map='{}';;
 esac
 modules="{\"cast-v8\":\"$PWD/loras/cast_kl_siglip/checkpoint\",\"cast-b02\":\"$PWD/loras/cast_v2_serve\",\"arc-v9\":\"$PWD/w46/exports/arc_gpt_v9\"}"
 for i in 0 1; do
  arm=$ONLY$i
  export V9_$flag=$i
  test ! -e evals/w50/$arm || exit 2
  echo starting $arm
  bash evals/w50/gate.sh "$arm" 1 6101 "$map" "$modules" >evals/w50/$arm.log 2>&1
  sleep 4
 done
 export V9_$flag=0
done
echo complete
