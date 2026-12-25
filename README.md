# F160 · 单卡训练Qwen3-0.6B做数学推理

**模型多答对了5道题，具体学到了什么？** 在同一张L20上，每题只答一次。整批评测时，F160把原来答错的95题改对，也把原来答对的90题做错。分题型看，缺条件题多对11道，数值题少对6道。这个差异推动了后续的配对训练实验。

[实验记录与分工](docs/study.md) · [训练实现](f160/train.py) · [逐轮回放](replay_rollouts.py) · [汇总结果](results/study.json) · [复算脚本](tools/study.py)

| 公开验证集 · 同一批1000题 | B160 · GRPO + AdamW | F160 · DAPO变体 + Muon | 错转对 | 对转错 | 净增 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 整批推理 | 55.9% | **56.4%** | 95 | 90 | +5题 |
| 每批128题 | 52.8% | **53.8%** | 102 | 92 | +10题 |

**两条路线从同一个SFT模型独立起跑。** NZhengye负责共同SFT和三阶段GRPO基线B160。陈梓民（[czm2270](https://github.com/czm2270)）负责补充题库、单卡F160训练实现、对照实验与复现工具。F160中的160指80轮采样、每轮两次参数更新。每题训练时采样4次，评测时只生成1次。

![80轮有效题组。绿色为主队列，橙色为补采新增，虚线为每轮至少20组的目标。](docs/rollouts.svg)

第45轮，64道主队列题中只有14组回答同时有对有错。模型现场补做18道，新增7个有效组。21个组分成11组和10组，各更新一次。全部80轮里，22轮触发了补采。随后我们用三个训练种子检验了一个问题，[调整题序能否让补采更少、单次作答更准？](docs/study.md#paired)

## 1. 没有显卡也能做的检查

使用Python 3.12标准库，在仓库根目录运行。第一条命令从公开汇总表计算有效题组、改对与退步的净差、三组配对实验的均值差。单元测试中依赖课程输入的两项会自动跳过。

```bash
python -B tools/study.py
python -B -m unittest discover -s tests -v
```

**复核原始记录**　Blackboard配套包保留了[课程提交时的代码](https://github.com/czm2270/qwen3-math-f160/tree/e8c41f982859f901e9fd92de2e49efb735bfff34)、课程题目、评分工具、逐题回答、权重和分词器。把包中的 `private/` 放在本仓库根目录，或设置环境变量 `F160_DATA` 指向它的绝对路径。以下命令不下载文件，也不启动模型。

```bash
python -B reproduce.py audit
python -B replay_rollouts.py
python -B tools/prepare_data.py
python -B tools/compare.py
python -B reproduce.py check-model
```

| 命令 | 可以核实的内容 |
| --- | --- |
| `audit` | 校验文件、核查80轮采样和160次更新，用外部评分函数重新判定四份留存回答，逐题核对题序和正误 |
| `replay_rollouts.py` | 回放21,432份采样的分组、补采、长度扣分和词元计数。安装训练依赖后可加 `--regrade` 解码并重判每份回答 |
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
