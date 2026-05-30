# AI 文本检测规避攻击

本项目用于 UCAS AI Security 文本生成检测任务，目标是在尽量保持语义不变的前提下，对文本进行改写，使检测模型更倾向于将其判断为 human text。

当前代码支持两种运行模式：

- `val`：验证集模式，只攻击 `label == 0` 的机器生成文本，`label == 1` 的人类文本保持不变。
- `test`：测试集模式，因为测试集没有 `label` 列，所以会攻击所有文本。

主要脚本：

- `run_attack.py`：生成规避攻击后的 CSV 文件。
- `prediction.py`：调用本地检测模型进行预测，输出 Excel 文件。
- `evaluate.py`：在有标签数据上计算评估指标。

## 【1】目录结构

```text
ai_security/
├── attacks/                         # 启发式候选文本生成器
├── data/                            # 输入数据和生成后的 CSV 文件
├── outputs/                         # 预测和评估输出
├── xlm-roberta-mage-200k-2ep-bs16/  # 本地检测模型
├── run_attack.py                    # 规避攻击主脚本
├── prediction.py                    # 检测模型预测脚本
├── evaluate.py                      # 评估脚本
└── README.md
```

## 【2】数据格式

输入 CSV 至少需要包含两列：

```csv
prompt,text
```

验证集还需要包含 `label` 列：

```csv
prompt,text,label
```

标签含义：

- `0`：机器生成文本
- `1`：人类文本

生成的攻击结果 CSV 只包含：

```csv
prompt,text
```

## 【3】生成规避攻击数据

### 验证集 val 模式

`val` 模式是默认模式，行为和原来一致：只攻击 `label == 0` 的机器文本，人类文本不修改。

```bash
python3 run_attack.py \
  --split val \
  --surrogate-model xlm-roberta-mage-200k-2ep-bs16 \
  --max-candidates 48 \
  --candidate-score-limit 16 \
  --selection-batch-size 64 \
  --detector-batch-size 256 \
  --min-similarity 0.82 \
  --device 0
```

`val` 模式默认路径：

```text
输入: data/UCAS_AISAD_TEXT-val.csv
输出: data/UCAS_AISAD_TEXT-val_evasion.csv
```

### 测试集 test 模式

测试集没有标签，因此 `test` 模式会攻击每一行文本。

```bash
python3 run_attack.py \
  --split test \
  --surrogate-model xlm-roberta-mage-200k-2ep-bs16 \
  --max-candidates 48 \
  --candidate-score-limit 16 \
  --selection-batch-size 64 \
  --detector-batch-size 256 \
  --min-similarity 0.82 \
  --device 0
```

`test` 模式默认路径：

```text
输入: data/UCAS_AISAD_TEXT-test1.csv
输出: data/UCAS_AISAD_TEXT-test1_evasion.csv
```

## 重要参数说明

- `--split {val,test}`：选择验证集模式或测试集模式。
- `--surrogate-model`：用于选择最佳候选文本的检测模型路径。
- `--max-candidates`：每条文本最多生成多少个候选改写。
- `--candidate-score-limit`：每条文本最多送入 surrogate 模型打分的候选数量。数值越小速度越快，但攻击效果可能下降；设为 `0` 表示不限制。
- `--selection-batch-size`：每次一起处理多少行数据。
- `--detector-batch-size`：Hugging Face pipeline 推理时的 batch size。
- `--min-similarity`：候选文本与原文的最低相似度要求，当前使用字符 4-gram Dice 相似度。
- `--max-length`：检测模型输入的最大长度，默认 `512`。
- `--device`：GPU 编号。`0` 表示第一张 GPU，`-1` 表示使用 CPU。

推荐的速度和效果折中参数：

```bash
--max-candidates 48 --candidate-score-limit 16 --selection-batch-size 64 --detector-batch-size 128
```

如果显存充足，可以尝试提高：

```bash
--detector-batch-size 256
```

如果攻击速度太慢，可以尝试降低：

```bash
--candidate-score-limit 8
```

## 【4】验证集评估流程

如果需要在验证集上测试攻击效果，可以先生成验证集攻击结果：

```bash
python3 run_attack.py \
  --split val \
  --surrogate-model xlm-roberta-mage-200k-2ep-bs16 \
  --output-path data/UCAS_AISAD_TEXT-val_evasion.csv \
  --device 0
```

再运行预测：

```bash
python3 prediction.py \
  --your-team-name val_evasion \
  --data-path data/UCAS_AISAD_TEXT-val_evasion.csv \
  --model-path xlm-roberta-mage-200k-2ep-bs16 \
  --result-path outputs \
  --batch-size 64 \
  --device 0
```

然后根据已有的验证集标签和评估脚本计算 AUC、准确率等指标。

```bash
python evaluate.py \
  --submit-path /root/data2/baijianing/ucas_assignment/ai_security/outputs \
  --gt-name /root/data2/baijianing/ucas_assignment/ai_security/data/UCAS_AISAD_TEXT-val_label
```

## 【5】当前攻击策略

当前攻击流程由“候选生成、相似度过滤、模型择优”三步组成。整体目标是在不大幅改变原文语义的前提下，尽量改变文本的表面风格和局部分布，使检测模型更倾向于输出较高的 `P(human_text)`。

### 1. 候选生成

`run_attack.py` 会调用 `attacks/heuristic.py` 中的 `HeuristicAttack`，为每条需要攻击的文本生成多个候选版本。候选生成策略包括：

- 词汇替换：将部分偏正式或高频机器文本表达替换为更自然的说法，例如把较书面的连接词换成更口语化的表达。
- 缩写改写：对英文文本使用 `it's`、`don't`、`can't` 等缩写形式，模拟更自然的人类写作习惯。
- 标点规范化：调整逗号、句号、分号、问号、感叹号周围的空格和标点使用方式。
- 句子切分：将过长或结构过于规整的句子拆分成更短的句子，降低机器生成文本常见的整齐句式特征。
- 句子顺序微调：在文本有多个句子时，对部分中间句进行轻微顺序调整，使整体行文更接近人工编辑痕迹。
- 开头改写：添加 `Put simply`、`In plain terms`、`The way I understand it is that` 等自然开头，改变文本首段分布。
- 过渡词插入：在第二句或句中加入 `In practice`、`For example`、`To be fair`、`More specifically` 等缓冲表达。
- hedge 表达插入：加入 `roughly`、`basically`、`in a sense`、`most of the time` 等弱化表达，模拟人类写作中的不确定性和主观表达。
- 插入括号说明：在英文长句中加入简短 parenthetical 片段，例如 `(in broad terms)`，增加局部行文变化。
- 轻微拼写扰动：对少量英文词加入常见轻微拼写错误，例如 `because -> becuase`。该策略只对较长英文文本启用，避免过度破坏可读性。
- 组合式改写：将词汇替换、缩写、标点调整、句子切分、开头改写、过渡词插入等策略叠加，生成更强的候选文本。

### 2. 相似度过滤

生成候选后，脚本会使用字符 4-gram Dice 相似度计算候选文本和原文之间的相似度。只有相似度不低于 `--min-similarity` 的候选才会保留。

默认参数为：

```bash
--min-similarity 0.82
```

如果希望攻击更保守，可以提高该值，例如：

```bash
--min-similarity 0.88
```

如果希望攻击更激进，可以适当降低该值，但需要注意语义保持风险。

### 3. 模型择优

如果指定了 `--surrogate-model`，脚本会把候选文本送入本地检测模型，并选择 `P(human_text)` 最高的候选作为最终输出。

例如：

```bash
--surrogate-model xlm-roberta-mage-200k-2ep-bs16
```

这相当于使用当前本地模型作为 surrogate detector，对候选文本进行黑盒式搜索。候选生成负责提供可能的改写方向，surrogate 模型负责从这些候选中选择最可能规避检测的一条。

为了控制速度，脚本提供了两个重要参数：

- `--max-candidates`：控制每条文本最多生成多少个候选。
- `--candidate-score-limit`：控制每条文本最多有多少个候选会被送入模型打分。

推荐配置：

```bash
--max-candidates 48 --candidate-score-limit 16
```

如果设置：

```bash
--candidate-score-limit 0
```

则表示所有通过相似度过滤的候选都会送入模型打分，攻击可能更强，但速度会更慢。

### 4. val 和 test 的差异

在 `val` 模式下，脚本只攻击 `label == 0` 的机器文本，`label == 1` 的人类文本会保持原样。这是为了符合验证集评估规则。

在 `test` 模式下，测试集没有标签，因此脚本会攻击每一行文本，并输出只包含 `prompt,text` 两列的提交文件。
