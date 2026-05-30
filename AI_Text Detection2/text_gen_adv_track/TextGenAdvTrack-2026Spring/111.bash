# 激活环境
conda activate textdet

# 评估指令
python evaluate.py \
  --submit-path /data1/projects/TextGenAdvTrack-2025Spring/detection/results \
  --gt-name UCAS_AISAD_TEXT-val_label