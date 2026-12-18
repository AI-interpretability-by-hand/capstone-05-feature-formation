# P5 · Reference report / 参考报告

[Brief · 任务](README.md) · [Saved measurements · 逐项结果](reference.json) · [Code · 代码](solution.py)

## Track feature formation during training

**At step 80 with seed 3, held-out MSE was 0.362 for the probe and 0.942 for the network. At step 160, the network reached 0.043 while the frozen control remained at 0.965.**

| Seed | Probe first crossing | Network first crossing | Frozen control by step 640 |
|---:|---|---|---|
| 3 | (40, 80] | (80, 160] | None |
| 11 | (40, 80] | (80, 160] | None |
| 37 | (40, 80] | (80, 160] | None |

With seed 3 the probe first gets worse, from about 0.797 at step zero to 0.957 at step 20. A trained probe on a fixed checkpoint and the native readout have different optimization histories. Nine checkpoints in one run provide one trajectory.


### What could invalidate the interpretation?

These brackets describe observations at scheduled steps. Unseen earlier crossings are possible. A large change under a different probe penalty would tie the estimated emergence time to the chosen readout. The task does not establish grokking.


### Transfer study

Save full training checkpoints on another task. Compare the change in held-out error after removing a fitted probe direction versus equal-norm random controls at the same layer. A predictive direction with no special intervention effect supports an accessibility claim only.


## 追踪训练中的特征形成

**种子 3 在第 80 步的测试均方误差分别为探针 0.362、网络 0.942。到第 160 步，网络降至 0.043，冻结对照仍为 0.965。**

三个种子的探针都在 (40, 80] 内首次观测到低于阈值，网络在 (80, 160] 内。冻结对照到第 640 步仍未观测到越过阈值。种子 3 的探针还先变差，从初始约 0.797 上升到第 20 步的 0.957。探针与原生输出层的优化历史不同。同一次运行的九个检查点只提供一条轨迹。

### 什么会推翻解释？

区间来自预设检查点，可能漏掉更早的短暂越界。若更换探针惩罚使时间大幅变化，就应将估计的形成时间限定在这项读出规则下。本项目不能据此断定出现了顿悟现象。

### 迁移研究设计

在另一项任务上保存完整训练检查点。在同层移除探针方向，并和等范数随机对照比较留出误差变化。若方向可预测却没有特别的干预效应，就只能报告其可读性。

The measurements above come from the packaged calculation. The transfer study is a proposed experiment. 上述测量取自本目录的实际计算。迁移研究为待执行的实验设计。
