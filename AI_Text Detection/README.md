# AI 生成文本检测

本目录是 TextGenAdvTrack 2026 Spring 中 AI 生成文本检测任务的实现代码。

本任务是一个二分类文本检测任务。给定 `prompt` 和 `text`，模型需要预测该文本由人类撰写的概率。

```text
label 0: machine-generated text，机器生成文本
label 1: human-written text，人类撰写文本
```

最终提交文件为 `<team-name>.xlsx`。在 `predictions` sheet 中，`text_prediction` 表示文本为人类撰写的概率，数值越大表示越可能是 human-written text。

## 方法概述

本项目没有从零训练大语言模型，而是基于已有的多语言预训练模型进行二分类微调。

整体流程如下：

```text
MAGE 数据集
    -> 文本过滤与分词
    -> xlm-roberta-base
    -> 二分类微调
    -> UCAS 验证集评估
    -> 概率校准
    -> 测试集预测
    -> 生成并提交 xlsx 文件
```

主要设置：

- 基础模型：`xlm-roberta-base`
- 训练数据集：`yaful/MAGE`
- 训练目标：二分类，其中 `LABEL_1` 表示 human-written text
- 预测输出：校准后的 `LABEL_1` 概率
- 概率校准公式：`p_calibrated = p_raw / (p_raw + threshold)`，默认 `threshold = 0.005`

课程要求禁止使用 M4 和 HC3 作为训练数据。本项目使用 MAGE 作为外部训练数据，课程提供的 UCAS 验证集仅用于评估和概率校准，不参与模型训练。

## 文件说明

```text
AI_Text Detection/
|-- README.md
|-- requirements.txt
|-- train_xlm_roberta.py      # 使用 MAGE 微调 xlm-roberta-base
|-- prediction.py             # 加载微调模型并生成提交 xlsx
|-- evaluate.py               # 课程给定评测脚本
`-- utils/
    |-- __init__.py
    `-- model_utils.py
```

## 环境配置

建议使用 Python 3.10。

```bash
conda create -n textdet python=3.10 -y
conda activate textdet
```

根据 CUDA 版本安装 PyTorch。例如 CUDA 12.1：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

安装其他依赖：

```bash
pip install -r requirements.txt
```

如果服务器访问 Hugging Face 较慢或无法访问，可以使用镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 模型训练

训练脚本 `train_xlm_roberta.py` 会下载 `yaful/MAGE` 数据集，读取其中的 `text` 和 `label` 字段，然后对 `xlm-roberta-base` 进行二分类微调。

### 小规模测试训练

正式训练前可以先用少量样本测试环境、GPU、数据下载和代码是否正常：

```bash
HF_ENDPOINT=https://hf-mirror.com python train_xlm_roberta.py \
  --dataset-name yaful/MAGE \
  --output-dir /data1/projects/TextGenAdvTrack-2025Spring/detection/model_outputs/xlm-roberta-mage-test \
  --max-train-samples 2000 \
  --max-eval-samples 500 \
  --train-batch-size 16 \
  --eval-batch-size 32 \
  --num-train-epochs 1 \
  --fp16
```

如果最后输出类似下面的信息，说明流程跑通：

```text
Saved fine-tuned model to .../xlm-roberta-mage-test
```

### 正式训练示例

下面是一个使用 100k 训练样本、10k 验证样本、训练 2 个 epoch 的示例：

```bash
HF_ENDPOINT=https://hf-mirror.com python train_xlm_roberta.py \
  --dataset-name yaful/MAGE \
  --output-dir /data1/projects/TextGenAdvTrack-2026Spring/detection/model_outputs/xlm-roberta-mage \
  --max-train-samples 100000 \
  --max-eval-samples 10000 \
  --train-batch-size 32 \
  --eval-batch-size 64 \
  --gradient-accumulation-steps 1 \
  --num-train-epochs 2 \
  --fp16
```

如果显存不足，可以降低 batch size，并使用梯度累积。例如：

```bash
HF_ENDPOINT=https://hf-mirror.com python train_xlm_roberta.py \
  --dataset-name yaful/MAGE \
  --output-dir /data1/projects/TextGenAdvTrack-2026Spring/detection/model_outputs/xlm-roberta-mage-200k-2ep-bs16 \
  --max-train-samples 200000 \
  --max-eval-samples 20000 \
  --train-batch-size 16 \
  --eval-batch-size 32 \
  --gradient-accumulation-steps 2 \
  --num-train-epochs 2 \
  --fp16
```

## 验证集评估

课程验证集文件示例路径：

```text
data/UCAS_AISAD_TEXT-val.csv
data/UCAS_AISAD_TEXT-val_label.csv
```

先使用微调后的模型生成验证集预测结果：

```bash
python prediction.py \
  --your-team-name xlm_roberta_val \
  --data-path /data1/projects/TextGenAdvTrack-2025Spring/detection/data/UCAS_AISAD_TEXT-val.csv \
  --model-path /data1/projects/TextGenAdvTrack-2025Spring/detection/model_outputs/xlm-roberta-mage \
  --result-path /data1/projects/TextGenAdvTrack-2025Spring/detection/results \
  --batch-size 64
```

将验证集标签文件复制到结果目录：

```bash
cp /data1/projects/TextGenAdvTrack-2025Spring/detection/data/UCAS_AISAD_TEXT-val_label.csv \
   /data1/projects/TextGenAdvTrack-2025Spring/detection/results/UCAS_AISAD_TEXT-val_label.csv
```

运行评测脚本：

```bash
python evaluate.py \
  --submit-path /data1/projects/TextGenAdvTrack-2025Spring/detection/results \
  --gt-name UCAS_AISAD_TEXT-val_label
```

`evaluate.py` 会在终端输出 AUC、F1、Precision、Recall，并在 `results` 目录下生成 `LeaderBoard.xlsx`，其中包含 AUC、Acc、F1、平均推理时间等指标。

## 概率校准

在 UCAS 验证集上，微调模型的原始 human 概率整体偏低。如果直接使用官方评测脚本中的固定阈值 `0.5`，很多 human 文本会被误判为 machine，导致 Recall 和 F1 较低。

因此，`prediction.py` 默认对模型输出的人类文本概率做如下校准：

```python
p_calibrated = p_raw / (p_raw + threshold)
```

默认阈值为：

```text
threshold = 0.005
```

这个校准会把：

```text
p_raw = 0.005
```

映射为：

```text
p_calibrated = 0.5
```

因此，官方评测脚本仍然使用 `0.5` 作为分类阈值，但它对应到模型原始分数上约等于使用 `0.005` 作为阈值。

这个变换是单调递增的，所以基本不改变 AUC，但可以改善固定阈值下的 Accuracy 和 F1。

如果想关闭校准，可以运行时添加：

```bash
--calibration-threshold 0
```

## 测试集预测

无标签测试集示例路径：

```text
data/UCAS_AISAD_TEXT-test1.csv
```

生成最终提交文件：

```bash
python prediction.py \
  --your-team-name YOUR_TEAM_NAME \
  --data-path /data1/projects/TextGenAdvTrack-2025Spring/detection/data/UCAS_AISAD_TEXT-test1.csv \
  --model-path /data1/projects/TextGenAdvTrack-2025Spring/detection/model_outputs/xlm-roberta-mage \
  --result-path /data1/projects/TextGenAdvTrack-2025Spring/detection/results \
  --batch-size 64
```

输出文件为：

```text
results/YOUR_TEAM_NAME.xlsx
```

其中包含两个 sheet：

- `predictions`：包含 `prompt` 和 `text_prediction`
- `time`：包含 `Data Volume` 和 `Time`

## 提交格式

`predictions` sheet 必须包含以下列：

```text
prompt,text_prediction
```

`time` sheet 必须包含以下列：

```text
Data Volume,Time
```

注意事项：

1. 不要修改列名。
2. 不要打乱样本顺序。
3. `text_prediction` 必须表示 human-written text 的概率。
4. 最终提交文件命名为 `<team-name>.xlsx`。

## GitHub 上传注意事项

代码可以上传到 GitHub，但不要上传数据集、模型权重、预测结果和缓存文件。

不要上传：

```text
data/
results/
model_outputs/
models/
checkpoint-*/
*.xlsx
*.csv
*.safetensors
*.bin
*.pt
*.pth
hf_cache/
__pycache__/
```

如果需要分享训练好的模型权重，建议通过网盘、GitHub Release 或 Git LFS 单独提供。GitHub 仓库中主要保留代码、README 和依赖文件。