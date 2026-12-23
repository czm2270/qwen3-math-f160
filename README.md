# F160 · Qwen3-0.6B数学推理强化学习

怎样让模型在只作答一次时，既能识别缺少条件的题，也能答对带有干扰信息的数值题？本仓库给出第7组在共同的监督微调（SFT）模型上开发的单卡强化学习方案。F160指80轮采样、每轮两次参数更新。原版三阶段GRPO第160批仅用于对照。

**助教复核**　Blackboard配套包内含本仓库的代码快照和独立的 `private/`。在解压目录中运行下方命令即可核查记录。公开仓库只含复现代码、配置、指纹和说明。课程题目、同组原始训练资料、判分器、逐题回答、模型与分词器随课程材料单独提供。

## 1. 没有显卡也能做的检查

在仓库根目录运行，使用Python 3.12标准库。只有公开代码时，单元测试会跳过两项需要课程输入的检查。

```bash
python -B -m unittest discover -s tests -v
```

将私有包的 `private/` 放在仓库根目录，或设置环境变量 `F160_DATA` 指向它的绝对路径。以下命令不下载文件，也不启动模型。

```bash
python -B reproduce.py audit
python -B tools/prepare_data.py
python -B tools/compare.py
python -B reproduce.py check-model
```

| 命令 | 可以核实的内容 |
| --- | --- |
| `audit` | 校验文件、核查80轮采样和160次更新，用外部评分函数重新判定四份留存回答，逐题核对题序和正误 |
| `prepare_data.py` | 从v3、v4题库和原批次重建主队列与备用题库，与当时的训练输入逐字节比对。可用 `--write 新文件路径` 另存 |
| `compare.py` | 按题逐一比较两版模型，分别统计改对、退步、缺条件判断和有解题误拒。输入错位时停止 |
| `check-model` | 校验F160模型、分词器、聊天模板等10个文件 |

这些检查复核已有记录。需要测量新一次生成的结果时，请使用下一节的命令。

## 2. 用最终权重重新推理

原实验使用Linux、单张NVIDIA L20、BF16和vLLM 0.11.0。训练与采样使用独立的Python环境。下面是重建环境的配置，GPU驱动需与各自的PyTorch构建兼容。可通过 `F160_INFER_PYTHON` 指向已有vLLM环境的Python解释器。

```bash
python3.12 -m venv .infer
.infer/bin/python -m pip install -r requirements/infer.txt
python3.12 reproduce.py evaluate
python3.12 tools/compare.py --candidate runs/eval
```

脚本按原题序分别用整批和每批128题推理。每题贪心生成一次，输入与输出总长上限9012词元，评分取最后一个答案框。两种批量的结果写到 `runs/eval/1000/` 和 `runs/eval/128/`。再次运行请设新的 `F160_OUTPUT`，并将比较命令的路径改成对应的 `$F160_OUTPUT/eval`。运行不会访问课程提交网站。

## 3. 从SFT起点训练

原实验从同组的SFT权重重新开始。原始起点可用时放入 `private/SFT/`，启动前逐文件核对指纹。只有最终F160权重时，可用课程指定的Qwen3-0.6B-Base和配套包中的同组训练输入重新训练SFT。新训练的SFT可能与历史权重不同，程序会记录实际指纹并将其纳入断点校验。

安装训练环境，另保留第2节的推理环境。

```bash
python3.12 -m venv .train
.train/bin/python -m pip install -r requirements/train.txt
export F160_DATA="${F160_DATA:-$PWD/private}"
```

**已有原始SFT时跳过下面这个命令块。** 重建时，在已分配的一张GPU上执行。将 `MODEL_DIR` 设为本机的课程基座目录。

```bash
export MODEL_DIR=/path/to/Qwen3-0.6B-Base
export STA324_OUTPUT="$PWD/sft-rebuild"
export PATH="$PWD/.train/bin:$PATH"
python "$F160_DATA/upstream/tools/prepare_sft.py"
bash "$F160_DATA/upstream/tools/run.sh" sft
export F160_REBUILT_SFT="$STA324_OUTPUT/sft/model"
```

在同一终端执行以下命令。建议先跑一轮，两次更新后检查保存和恢复，再继续到第80轮。后一次命令指定目标总轮数。切换起点或修改代码时，请换用新的输出目录。

```bash
.train/bin/python reproduce.py check-train
.train/bin/python reproduce.py train --rounds 1
.train/bin/python reproduce.py train --rounds 80
F160_OUTPUT="$PWD/retrained-eval" .train/bin/python reproduce.py evaluate --model runs/work/snapshots/ckpt-080
python3.12 tools/compare.py --candidate retrained-eval/eval
```

默认输出目录是 `runs/`。训练在第1轮及每10轮保存完整断点，保留模型、Muon动量、随机状态和备用队列位置。应为全部断点、采样记录和临时文件预留足够空间，建议至少60GB。可以通过 `F160_SCRATCH` 指定已有的本地临时目录。采样进程的日志在 `runs/worker.log`。训练需要启用Python断言。

## 4. 实验是怎样设计的

| 环节 | 实现和检查 |
| --- | --- |
| [题单重建](tools/prepare_data.py) | 从原160批题号恢复顺序，排除已标记题和与留出材料冲突的来源、相同题面及数字遮盖模板。验证题面只用于排重。主队列5108题次，备用2768题 |
| [采样](f160/infer.py) | 相邻两个原始批次合成一轮，每题生成4次，温度0.8，top-p为0.95。补采沿用本轮策略 |
| [组内比较](f160/problem.py) | 只保留至少答对一次、答错一次的题组。少于20组时，从备用题库补抽，跳过本轮已出现的题面和来源 |
| [奖励和损失](f160/train.py) | 正确加1，错误减1。超过1536词元后线性扣分，2048词元时扣满1分。组内标准化奖励，按生成词元平均，概率比裁剪区间为0.80至1.28 |
| [更新](f160/core.py) | 先算好两批旧策略对数概率，再分两批更新。Muon只训练注意力和前馈层的196个矩阵。嵌入和归一化层冻结 |
| [对照](tools/compare.py) | 观察同一题在换模型和换批量后是否改变正误，分别检查缺条件题和数值题，避免用一个总分概括全部变化 |

具体参数见[训练配置](config/recipe.json)，外部输入见[文件指纹](config/inputs.json)。采样和损失借鉴[DAPO](https://arxiv.org/abs/2503.14476)，在单卡四答条件下实现。原版SFT及三阶段GRPO由组内同学完成，代码源版本为 `76bbe17`。本仓库独立提供F160扩展，保留同组提供的判分接口。

公开验证反映同一题集上的表现。不同批量、硬件和训练随机性都可能改变结果。这组对照同时改变了优化器、采样和损失，无法把总分差单独归因于Muon或某一项策略。
