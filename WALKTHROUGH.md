# P5 · Track feature formation during training / 追踪训练中的特征形成

[Project brief · 项目说明](README.md)

## 1. Turn a claim into a timeline · 把问题变成时间问题

[starter.py · 37](starter.py#L37)

When did a network learn a feature? One answer is the first time a probe could recover it. Another is the first time the network predicted it reliably using its own output weights. Today you will train a small network from scratch and compare those two clocks. Pick a threshold before looking at the learning curves.

网络何时学会某个特征？一种答案是探针首次能恢复它，另一种是网络自身的输出权重首次能稳定预测它。今天从头训练小网络，比较两条时间线。看曲线之前先定阈值。

## 2. Construct a product of signs · 构造符号乘积

[solution.py · 13](solution.py#L13)

Start with two signs, each taking positive one or negative one. The target is their product. Equal signs give positive one, and unequal signs give negative one. Draw these labels at the four corners of a square. Try drawing a straight line that separates the two positive corners from both negative corners. The geometry explains the need for a nonlinear feature.

两个符号各取正一或负一，目标是乘积。同号得正一，异号得负一。画在正方形四角，试着用一条直线把两类分开。这种几何结构解释了为何需要非线性特征。

## 3. Keep the labels clean · 区分输入与标签

[solution.py · 17](solution.py#L17)

Add Gaussian noise to the two observed coordinates and generate a third coordinate independently. The label still comes from the original signs. The third coordinate is a nuisance variable. Generating all four sign pairs on every pass keeps the label balance exact, even in a small sample. A constant prediction of zero therefore has mean squared error one.

前两维观测加高斯噪声，第三维独立生成。标签仍由原始符号决定，第三维是干扰变量。每轮都有四种符号组合，标签严格平衡。恒预测为零时均方误差就是一。

## 4. Freeze the split · 切分训练和测试

[solution.py · 54](solution.py#L54)

Read the first column of the saved table. Zero puts a row in the training set and one places it in the test set. The middle three columns are the input. The last column is the target. Verify that two hundred and fifty six rows enter optimization and one hundred and twenty eight remain for the checkpoint measurements.

表格首列为零表示训练，一表示测试。中间三列是输入，末列是目标。核对用于优化的二百五十六行和留作检查点测量的一百二十八行。

## 5. List the four parameters · 读出参数形状

[solution.py · 23](solution.py#L23)

Initialize three input channels and ten hidden units. The first weight matrix has three rows and ten columns. Its bias has ten entries. A separate ten component vector combines hidden features, and a scalar bias completes the prediction. Save a copy of each parameter. We will reuse that initial state to construct a paired control.

初始化三个输入通道和十个隐单元。首个权重矩阵三行十列，偏置十维。另一个十维向量合并隐特征，最后加标量偏置。保存参数副本，稍后用相同初态做配对对照。

## 6. Trace the forward pass · 画出前向计算

[solution.py · 29](solution.py#L29)

Follow a single example through the model. Multiply by the first weight matrix, add the hidden bias and apply the hyperbolic tangent element by element. Keep the resulting ten numbers. The network takes their dot product with its output weights and adds a bias. Return both the hidden state and the scalar prediction from this same computation.

单个样本先乘首层权重，加偏置，逐元素取双曲正切。保存这十个数。网络用它们和输出权重做内积再加偏置。同一次前向同时返回隐状态和标量预测。

## 7. Start the backward pass · 计算损失导数

[starter.py · 37](starter.py#L37)

For the first task, write the training objective as one half of the mean squared error. Differentiating a squared residual brings down a factor of two, which cancels the half. The derivative with respect to each prediction is its signed residual divided by the number of examples. Check that sign before subtracting the gradient in the update.

第一题训练目标为均方误差的一半。平方求导的二与二分之一抵消，每个预测的导数就是带符号残差除以样本数。做梯度下降之前先核对符号。

## 8. Propagate through the hidden state · 从输出回到隐层

[solution.py · 39](solution.py#L39)

Take the outer product of the residual vector with the current output weights. Each example now has one derivative per hidden unit. Multiply by one minus the square of the hidden activation. This is the derivative of the hyperbolic tangent expressed in terms of its output. Using the squared preactivation here would give the wrong gradient.

残差向量与当前输出权重做外积，每个样本得到每个隐单元的导数。乘一减隐激活的平方，这是用输出表达的双曲正切导数。误用预激活的平方会产生错误梯度。

## 9. Update all parameters together · 同步更新四组参数

[solution.py · 41](solution.py#L41)

Multiply the transposed input by that hidden derivative matrix to obtain the weight gradient. Sum over rows to obtain the hidden bias gradient. The readout gradient uses the transpose of the hidden activations. Compute all four gradients at the same parameter values. Updating the readout first would contaminate the backward calculation with information from a future step.

用输入转置乘隐层导数矩阵得到权重梯度，沿行求和得到偏置梯度。读出梯度使用隐激活的转置。四组梯度应来自同一批参数，若先改读出，就把下一步的信息带入了反传。

## 10. Test both gradients and side effects · 检验差分和副作用

[test_project.py · 19](test_project.py#L19)

The update test saves the original parameters before calling your function. It then makes tiny positive and negative perturbations to one entry at a time. Compare the numerical derivative with the change in the returned parameter. The test also checks that the old parameters stayed intact. Otherwise the frozen control would begin moving behind our backs.

更新测试先保存原参数，再逐个元素做正负小扰动。对比数值导数与返回参数变化。测试还检查旧参数是否保持原样，否则冻结对照可能也跟着变化。

## 11. Fit a fresh probe · 拟合独立探针

[starter.py · 43](starter.py#L43)

For the second task, freeze the current network while fitting a separate ridge regression. It receives the training hidden states and labels. Fit it from scratch at every checkpoint. We want to know how accessible the product is at that moment. Carrying probe weights forward could introduce a delay due to the probe's own optimization history.

第二题冻结当前网络，用训练隐状态和标签拟合独立岭回归。每个检查点都从头拟合，测量当时乘积的可读性。沿用探针旧权重会引入它自身优化历史造成的延迟。

## 12. Leave the intercept unpenalized · 让截距自由变化

[solution.py · 48](solution.py#L48)

Center the hidden states and the target using their training means. Form the Gram matrix of the centered states and add the penalty times an identity matrix. Solve the resulting linear system for the weights. When applying those weights to test states, subtract the same training mean and restore the training target mean at the end.

用训练均值中心化隐状态和目标。计算中心化状态的格拉姆矩阵，加上惩罚系数乘单位阵，解线性方程得到权重。测试时仍减训练均值，最后加回训练目标均值。

## 13. Check ridge regression by hand · 手算岭回归

[test_project.py · 38](test_project.py#L38)

The test uses a single feature with training values zero, one and two. Its centered sum of squares is two. The centered feature and target have dot product four. With a penalty of two, the slope becomes one. Restore the intercept and the two test predictions are three and nine. Shift every input by seventeen and verify that neither changes.

测试的单特征训练值为零、一、二。中心化平方和为二，与中心化目标内积为四。惩罚为二时斜率为一。还原截距后两个预测是三和九。全部输入平移十七，两个预测都应不变。

## 14. Construct a frozen control · 构造冻结对照

[solution.py · 57](solution.py#L57)

Make two independent copies of the initial parameter list. One preserves the hidden layer at its initial values. The other contains the trainable readout for the frozen condition. At every step, update that readout using its own prediction error, then combine it with the original hidden parameters. Let the full network update every parameter in parallel.

独立复制两份初始参数，一份保存初始隐层，另一份用于冻结条件的可训练读出。每一步用冻结对照自身的误差更新读出，再和原始隐层组合。同时完整网络更新全部参数。

## 15. Score three predictors on the same examples · 在同一批样本上打分

[solution.py · 62](solution.py#L62)

At each checkpoint, calculate test predictions from the fresh ridge probe, the fully trained network at its current step, and the network whose hidden parameters stayed fixed. Compare all three against the same target array. Report the ordinary mean squared error here. This reported value is twice the training objective because we removed the factor of one half.

每个检查点分别计算新拟合探针、当前完整网络、冻结隐层网络的测试预测，并对同一组目标打分。这里报告普通均方误差，去掉二分之一后正好是训练目标的两倍。

## 16. Audit the step counter · 检查时间标签

[solution.py · 60](solution.py#L60)

Stop at step zero before the first parameter update. The network and the frozen control should make identical predictions because they share the initial parameters. The ridge probe can differ immediately, since it has already fitted the training labels. If the first two network errors disagree at zero, inspect initialization and update order before interpreting any learning curve.

第一次更新前先记录零步。完整网络和冻结对照初始参数相同，预测应一致。岭探针已拟合过标签，可以立刻不同。若零步两个网络的误差不同，先检查初始化和更新顺序。

## 17. Read the initial signal · 读出初始信号

[reference.json · 4](reference.json#L4)

Open the first seed in the reference output. At initialization the probe already reaches an error of about zero point eight, while the network is a little above one. Random nonlinear features can carry useful information before training. The relevant comparison is therefore the change from initialization under the same probe, evaluated on the same held out rows.

参考输出首个种子初始化时，探针误差已约零点八，网络略高于一。随机非线性特征在训练前就可能含有用信息。因此要看同一探针规则、同一留出样本下相对初始化的变化。

## 18. Notice the early reversal · 先变差再变好

[reference.json · 23](reference.json#L23)

At step twenty, the same probe has moved closer to the constant predictor's error. Its performance temporarily deteriorates even while the trained network's error falls. Plot both traces without smoothing over this interval. An assumption that every useful internal feature must become monotonically more accessible would already fail for this measurement on this seed.

第二十步探针误差更接近恒定预测器，暂时变差，而网络误差在下降。画图时保留这段变化。对这个种子和测量规则来说，特征可读性必须单调提升的假设已经不成立。

## 19. Inspect step eighty · 观察第八十步

[reference.json · 34](reference.json#L34)

With seed three at step eighty, the probe error is approximately zero point three six two. The network remains around zero point nine four two. The frozen control is close to one. Using a threshold of one half, the probe has crossed the threshold and the trained output has yet to cross. This is a statement about sampled checkpoints.

种子三在第八十步时，探针误差约零点三六二，网络约零点九四二，冻结对照接近一。以二分之一为阈值，探针先越过，网络尚未越过。这个判断只针对已采样的检查点。

## 20. Bound the observed transition · 给时间加上区间

[reference.json · 40](reference.json#L40)

At step one hundred and sixty, the trained network error has fallen to about zero point zero four three. The frozen control stays near zero point nine six five. The observed network transition is bracketed by steps eighty and one hundred and sixty. Reporting an exact delay of eighty steps would assume changes at the sampling boundaries.

第一百六十步网络误差约零点零四三，冻结对照约零点九六五。观测到的网络过渡被夹在第八十步和第一百六十步之间。说延迟恰为八十步等于假定变化发生在采样边界。

## 21. Increase the checkpoint frequency · 加密记录频率

[solution.py · 10](solution.py#L10)

Repeat the run with a checkpoint every five steps up to step one hundred and sixty. Keep the seed and optimizer fixed. The original shared checkpoints should agree numerically. For each predictor, record the last sampled step above the threshold and the next sampled step below it. Compare these narrower brackets with the original coarse schedule.

重新运行到一百六十步，每五步保存一次，种子和优化器不变。共同检查点的结果应一致。记录每个预测器首次跨越前后的采样步，比较加密后和原始计划的区间。

## 22. Compare independent initializations · 跨种子汇总

[solution.py · 74](solution.py#L74)

Repeat the comparison for seeds eleven and thirty seven. Pair the three measurements within each seed. The checkpoints along one run are highly dependent because they share the optimization trajectory. Counting every checkpoint as another independent training experiment would inflate your sample size. Preserve each full curve alongside any summary across the three initializations.

对种子十一和三十七重复比较，种子内三项测量保持配对。同一次训练的检查点共享优化路径，彼此高度相关。不能把每个检查点当独立训练。汇总三个初始化时保留每条完整曲线。

## 23. Vary the probe capacity · 改变探针能力

[solution.py · 45](solution.py#L45)

For a sensitivity study, recompute the probe with a smaller ridge penalty at every saved step. Do this without modifying training. If the apparent transition moves earlier, the measurement depends on which weak directions the probe is allowed to amplify. Keep the original penalty as your primary comparison and label the new curve as a secondary analysis.

敏感性分析时在每个检查点把岭惩罚调小，训练完全不动。若过渡提前，说明测量受探针能放大哪些微弱方向的影响。保留原始惩罚作为主要比较，新曲线标为补充分析。

## 24. Ask a causal follow-up · 设计因果追问

[test_project.py · 45](test_project.py#L45)

Finish with a causal question. At an early and a late checkpoint, subtract the component along the probe direction from the hidden state. Compare the change in network error with norm matched random directions. A probe that predicts well yet has no distinctive effect on network behavior would narrow your conclusion to accessibility at that checkpoint.

最后做因果追问。在早晚两个检查点，去掉隐状态沿探针方向的分量，与等范数随机方向比较网络误差变化。若探针预测很好却没有独特行为效应，结论应收窄到该检查点上的可读性。
