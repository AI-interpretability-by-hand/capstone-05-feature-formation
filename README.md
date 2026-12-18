# P5 · Track feature formation during training

**When can a probe read the product of two signs, and when does the network’s own output catch up?**

[中文任务](#zh) · [Worked tutorial](WALKTHROUGH.md) · [Reference report](REPORT.md)

## Set up

Use Python 3.10–3.13 with NumPy. The included files run on a CPU, without API keys, model downloads or external data. Run commands in this folder. On Windows, use `py` in place of `python` if needed.

```sh
python -m pip install -r requirements.txt
python test_student.py
```

The first run should fail at each unfinished task. Edit the three marked blocks in [starter.py](starter.py). Preserve the function signatures. Rerun the tests after each block. Record your prediction before looking at [solution.py](solution.py).

### Optional PyTorch run

With a matching [PyTorch installation](https://pytorch.org/get-started/locally/), run `python gpu.py --device auto --check` for the companion implementation and the NumPy comparison. Use `--device cuda` to require CUDA, or `--device cpu` to run PyTorch on the CPU. Record the actual device when reporting timings. The core starter and tests need only NumPy.

## Data and measurement

For each of four sign pairs, add independent Gaussian noise with standard deviation 0.12 and an independent third input with standard deviation 0.4. The target is the product of the original signs. Each block contains all four sign pairs. Train on 256 rows and evaluate on 128. A constant zero predictor has mean squared error one.


The network has a width-ten tanh layer and a scalar affine output. Train by full-batch gradient descent on half the mean squared error. Report ordinary mean squared error. Independently fit a ridge probe to each checkpoint’s hidden states. Its slope solves (HᵀH + I)w = Hᵀy for centered training states and labels. Do not penalize the intercept.


## Assignment

1. Compute all four gradients simultaneously and preserve the original parameter arrays.
2. Fit a fresh probe at each of nine checkpoints using training statistics only.
3. From matched initial states, compare probe, network and a separately trained head on frozen features. For each seed, bracket the first observed crossing below MSE 0.5.


**Independent study.** Repeat using every fifth step through 160. Verify equality at shared checkpoints. Change the ridge penalty by a factor of ten without retraining the network. Plot the resulting transition brackets by seed and explain any apparent ordering changes.


Submit three learning curves, a frozen-feature control and crossing intervals under a second checkpoint schedule. Include your completed code, hypotheses, row counts, a labeled figure, and a one-page report. Explain one result that would make you revise your interpretation.

## Check your work

```sh
python test_student.py
python starter.py
python -m unittest -v
python solution.py
```

The first two commands run your code. The last two run the reference tests and solution. The [saved run](reference.json) is an audit trail. Compare the scientific quantities with tolerances. Minor numerical differences are possible across platforms. The checks include independent inputs and invariants. Passing them covers implementation only.

## Rubric · 100 points

| Points | Evidence |
|---:|---|
| 10 | A prediction with the expected sign or failure case, recorded before the run |
| 30 | Ten points per tested function, `step`, `probe`, `trajectory` |
| 15 | Exact data split or pairing, input provenance, recorded environment and repeatable command |
| 15 | Complete result table, annotated visual and a calculation checked by hand |
| 20 | Independent study with a controlled change, predicted outcome and executed check |
| 10 | A defensible limit on the claim and a concrete disconfirming observation |

<a id="zh"></a>

## 追踪训练中的特征形成

**探针何时能读出两个符号的乘积？网络自己的输出何时才跟上？**

在本目录运行页首命令。使用 Python 3.10 至 3.13 和 NumPy，普通 CPU 即可，无需额外权重和数据。Windows 如需使用 Python 启动器，可将命令里的 `python` 换成 `py`。第一次运行 `python test_student.py`，未完成的任务会报错。在 [starter.py](starter.py) 中按标记完成三处函数，保留函数签名。先写下预测，逐步运行测试，最后再对照参考实现。

### 可选的 PyTorch 对照

安装与平台匹配的 [PyTorch](https://pytorch.org/get-started/locally/) 后，运行 `python gpu.py --device auto --check`，并对照 NumPy 结果。指定 `--device cuda` 强制使用 CUDA，或 `--device cpu` 在 CPU 上运行。记录耗时时注明实际设备。核心练习和测试只需要 NumPy。

### 数据与测量

在四种符号组合上加标准差 0.12 的独立高斯噪声，另加标准差 0.4 的独立第三输入。目标是原始符号乘积。每个块包含四种组合，训练 256 行，测试 128 行。恒预测零时均方误差为一。

网络包含十个双曲正切单元和一个仿射输出。对均方误差的一半做全批梯度下降，报告普通均方误差。每个检查点另拟合岭探针。训练状态和标签中心化后，斜率满足 (HᵀH + I)w = Hᵀy，截距不受惩罚。

### 实验任务

1. 同步计算四组梯度，保留更新前数组。
2. 九个检查点各自只用训练统计量拟合新探针。
3. 同一初态下比较探针、完整网络与冻结特征后独立训练的输出层。每个种子分别报告均方误差首次观测到低于 0.5 的区间。

**独立研究。** 到第 160 步为止每五步测一次，验证共同检查点上的结果一致。保持网络不变，将岭惩罚改动十倍。分种子画出过渡区间，解释表观先后次序是否改变。

提交三条学习曲线、冻结特征对照和改变检查频率后的时间区间。附上完整代码、预先写下的假说、数据行数、带标注的图和一页报告。说明什么结果会让你改变解释。

运行上方核对区的四条命令。前两条检查并运行你的代码，后两条检查并运行参考实现。与 [参考输出](reference.json) 比较时允许浮点误差。测试通过只占实现部分的分数。[逐步讲解](WALKTHROUGH.md) 按视频顺序定位到文件与代码行。[参考报告](REPORT.md) 给出基线结果和进一步检验。

### 评分标准 · 100 分

| 分数 | 依据 |
|---:|---|
| 10 | 运行前写明预期方向或失败情形 |
| 30 | 三个函数各 10 分，要求实现正确并通过测试 |
| 15 | 划分或配对正确，注明数据来源、运行环境和复现命令 |
| 15 | 完整表格、有标注的图、至少一项手算核对 |
| 20 | 独立研究包含受控改变、可检验预测和实测结果 |
| 10 | 说明结论适用范围，并给出具体的反驳条件 |

## Reproduction record · 复现记录

[Background paper · 对读文献](https://arxiv.org/abs/2301.05217) · Nanda et al. · Progress measures for grokking via mechanistic interpretability

[Related chapters · 对读章节](https://ai-interpretability-by-hand.chris02.chatgpt.site/#06) · 06 · 23 · T9 · A4

The original teaching dataset in [data.csv](data.csv) comes from `generate()` in this folder. The first test regenerates it in memory and compares every row. Run used Python 3.12 and NumPy 2.3.5. 教学数据由本目录的 `generate()` 产生。第一项测试会在内存中重新生成并逐行核对。参考运行使用 Python 3.12 和 NumPy 2.3.5。

SHA-256 · `9e6a19ecf0d587828d335bab57ff931ef79f793fce5095d3c03fd86db96d2716`
