set -eu
export CUDA_VISIBLE_DEVICES=1 RANK=128
export V9_ARC_STAGGER=0 V9_CAST_PAIRWISE=0 V9_CODE_DOCTEST=0 V9_RIDDLE_COT=0 V9_PIC_LEN_CHECK=0 V9_POEM_REV_ANCHOR=0 V9_MATH_CALC_RETRY=0
map='{"picture":"pic3","riddle":"pic3","cast":"cast-v8"}'
modules="{\"pic3\":\"$PWD/loras/picture_v3_delta_r128\",\"cast-v8\":\"$PWD/loras/cast_kl_siglip/checkpoint\"}"
for ONLY in arc code cast; do
 export ONLY
 for V9_DEFAULT in 0 1; do
  export V9_DEFAULT V9_ARC_COLOR_TTA=0 V9_CODE_DIVERSE_CODET=0 V9_CAST_MULTI_CROP=0
  case $ONLY in
   arc) export V9_ARC_COLOR_TTA=$V9_DEFAULT;;
   code) export V9_CODE_DIVERSE_CODET=$V9_DEFAULT;;
   cast) export V9_CAST_MULTI_CROP=$V9_DEFAULT;;
  esac
  arm=$ONLY$V9_DEFAULT
  if test -f evals/w43/$arm/done; then continue; fi
  echo "$(date) $arm"
  bash evals/w43/gate.sh "$arm" 1 6101 "$map" "$modules" >evals/w43/$arm.log 2>&1
  tail -3 evals/w43/$arm.log
 done
done
echo finished