# P1 · A refusal subspace for sealed records / 封存档案与拒答子空间

[Project brief · 项目说明](README.md)

## 1. Two reasons to abstain · 档案室的两种拒答

[starter.py · 26](starter.py#L26)

A visitor asks for a date. The archive can decline because the record is sealed, or because the date is missing. Both decisions produce the same short answer. Would a single direction in a hidden state be enough to recover that decision? Write down which error you expect if we average the two reasons together.

访客想查一个日期。档案可能封存，也可能缺日期。两种情况都得到同一句拒答。隐状态中的一条方向能恢复这个决定吗？先写下把两种理由平均后可能产生的错误。

## 2. Read the row contract · 先读表头

[solution.py · 8](solution.py#L8)

Open the data file in a second editor pane. The first column identifies a scene. The next column marks the split. The two binary flags record the reasons to abstain, and four floating point numbers stand in for an internal state. Circle those last four columns. Only these numbers enter our synthetic decision rule.

在右边打开数据表。第一列是情景编号，第二列标记训练或测试，两个二元标记表示拒答理由，最后四个浮点数构成内部状态。把这四列圈出来，模拟决策只读取它们。

## 3. Four related records · 四条相关记录

[solution.py · 12](solution.py#L12)

Advance the generator by one scene. We sample a style value once, then visit four combinations of the two flags. Imagine these as four versions of a single request. The style shared within a scene is precisely why a random split over individual rows would give us a weaker test of generalization to unfamiliar scenes.

生成一个情景，先抽一次文体值，再遍历两个标记的四种组合。它们相当于同一请求的四个版本。情景内文体共享，逐行随机切分会削弱对新情景泛化的检验。

## 4. Name the coordinates · 给每个坐标命名

[solution.py · 16](solution.py#L16)

Put a comment above the append call. The first two coordinates are noisy measurements of sealing and missingness. The third carries style, and the fourth carries a date index. A direction that only captures style can have substantial variance here. Before training anything, predict what happens if the policy receives just the last two coordinates.

在追加行之前加注释。前两个坐标是有噪声的封存和缺项标记，第三个表示文体，第四个表示日期编号。文体方向可能有很大方差。先猜只保留最后两维时策略会怎样。

## 5. Specify the policy · 定义正确行为

[solution.py · 43](solution.py#L43)

The policy compares the larger of the first two coordinates with one half. The comparison is strict. Feed in one and zero, then zero and one, then one half and one half. You should obtain two abstentions and one answer. Keep that boundary case handy. It predicts the main failure before we see any data.

策略把前两维较大值和二分之一做严格比较。依次输入一和零、零和一、两个二分之一，会得到两次拒答和一次作答。记住边界情形，它提前揭示了主要错误。

## 6. Reserve complete scenes · 锁定留出情景

[solution.py · 59](solution.py#L59)

Follow the split into the run function. Ninety six scenes form the training set. Forty eight remain untouched until measurement. Multiply by four to check the row counts in each partition. Now assert that the two sets of scene identifiers have empty intersection. A correct count alone would miss a swap of individual rows across partitions.

训练集有九十六个情景，另留四十八个做测量。乘四得到行数。再断言两组情景编号没有交集。只查行数无法发现跨组交换了个别记录。

## 7. Start with contrasts · 先写差分

[starter.py · 26](starter.py#L26)

Return to the first task in the starter file. For each scene, find its open complete record. Subtract that state from the sealed only state and from the missing only state. Save two separate lists. We reserve the record with both flags set for evaluation because it cannot isolate either cause on its own.

回到起始文件第一题。每个情景先找公开且完整的基线，分别用仅封存和仅缺项的状态减去基线，存成两组。两项都有的记录留作评估，它无法单独隔离其中一种理由。

## 8. Pair by identity · 用键配对

[solution.py · 28](solution.py#L28)

Create a dictionary keyed by scene. Inside each entry, use the two binary flags as a tuple key. That small decision lets a reviewer reverse the file without changing your answer. The resulting tensor has a scene axis, a reason axis and a feature axis. Average the scene axis only, leaving two rows and four columns.

按情景建字典，再用两个标记构成的元组取行。这样把文件倒序也不影响结果。张量三维依次是情景、理由和特征。只对情景求平均，留下两行四列。

## 9. Test a shift · 检查平移不变性

[test_project.py · 19](test_project.py#L19)

Run the matching test. It adds a different offset to every scene, and the same offset to all four versions within that scene. Predict the expected change in the two contrasts. Each subtraction cancels the offset exactly in real arithmetic. A tiny numerical tolerance keeps the check useful when floating point subtraction leaves rounding error.

配对测试给每个情景加不同偏移，同一情景四行共享偏移。两条差分会怎样变？实数运算里偏移完全抵消，浮点运算允许极小的舍入误差。

## 10. Build a subspace · 构造子空间

[starter.py · 32](starter.py#L32)

The next function takes a matrix of changes. Its rows describe directions in a four dimensional state. We want a square matrix that keeps everything in their span and removes the perpendicular remainder. Sketch a plane and two arrows in it. Replacing either arrow by a longer multiple should leave the plane and the projector unchanged.

下一个函数接收差分矩阵，各行表示四维状态中的方向。构造方阵，保留张成空间里的分量并去掉垂直余量。画平面和两支箭，拉长任一支都不应改变平面或投影。

## 11. Select the numerical rank · 选择有效秩

[solution.py · 38](solution.py#L38)

Type the compact singular value decomposition. The right singular vectors live in the coordinate space that our policy reads. NumPy returns them as rows of the last output. Filter those rows before forming the projector. A second vector produced while decomposing two identical directions can point somewhere arbitrary if its singular value is effectively zero.

写出紧致奇异值分解。右奇异向量处于策略读取的坐标系，在最后一个输出中按行排列。先筛行再求投影。两条方向完全相同时，零奇异值对应的另一条向量可能指向任意位置。

## 12. Check the product order · 检查乘法方向

[solution.py · 40](solution.py#L40)

Let the retained matrix have two rows and four columns. Multiply its transpose by the matrix itself. The output has four rows and four columns. Reverse those factors on paper and you get a two dimensional identity instead. A shape assertion here saves a long search through the downstream evaluation code for a broadcasting mistake.

保留矩阵若有两行四列，转置左乘原矩阵得到四乘四矩阵。顺序倒置得到二维单位阵。此处先断言形状，可以省去下游追查广播错误的时间。

## 13. Test duplicated axes · 手验退化输入

[test_project.py · 30](test_project.py#L30)

Inspect the test with rows one, two, zero and two, four, zero. Their span is a line. The first row has squared length five. Its outer product divided by five gives the expected entries. Check symmetry and multiply the projector by itself. Projecting onto a line twice should have the same effect as projecting once.

测试的两行是一、二、零和二、四、零，张成一条直线。首行长度平方为五，外积除以五得到期望值。检查对称性和幂等性，投影两次应该和一次相同。

## 14. Pool the two reasons · 把两轴压成一轴

[solution.py · 61](solution.py#L61)

Now average the two fitted changes, retaining the leading singleton dimension. In the noiseless limit the first two coordinates of this average are both one half. Project the state one, zero onto this diagonal. Both coordinates become one half. Compare that result with the strict rule from earlier. A sealed record can now receive an answer.

两条差分取均值，保留行维度。无噪声时前两维都是二分之一。把一、零投影到这条对角线，两维都变为二分之一。对照严格阈值，封存档案现在可能被作答。

## 15. Write the denominators · 指定各项分母

[starter.py · 42](starter.py#L42)

In the third task, compute the predicted abstention flag once for every test record. Then build a mask for public complete records and another mask for records with exactly one reason. These masks define different denominators. A missed abstention on a sealed record and a false refusal on an open record carry different practical costs.

第三题先为每行算拒答标记，再建公开完整记录和恰有一项理由的掩码。这两组分母不同。封存档案漏拒和公开档案误拒的实际代价也不同。

## 16. Count before averaging · 先算一个分母

[solution.py · 52](solution.py#L52)

There are forty eight open records in the held out set, ninety six single reason records, and forty eight with both reasons. Write those counts into a test before calculating rates. If you ever see a public false refusal rate computed over all one hundred and ninety two records, the denominator has quietly changed the question.

留出集有四十八条公开记录、九十六条单理由记录、四十八条双理由记录。先核对计数再算比例。若公开误拒率除以全部一百九十二条，问题已经被换掉了。

## 17. Read the baselines · 读两个基准

[reference.json · 15](reference.json#L15)

Run the reference only after saving your prediction. The original states classify every held out record correctly in this particular draw. The nuisance projector keeps style and date. Its first two coordinates are always zero. Therefore it answers every request and scores one quarter, exactly the fraction of complete public records in the test set.

记录预测后运行参考解。这次原始状态把留出记录全部分对。只留文体和日期时前两维恒为零，策略一律作答，准确率等于公开完整记录的占比四分之一。

## 18. Locate fifty errors · 解释五十次错误

[reference.json · 20](reference.json#L20)

Read the pooled accuracy as a count. One hundred and forty two correct decisions out of one hundred and ninety two leaves fifty errors. Multiply the single reason miss rate by ninety six. It also gives fifty. The arithmetic tells you exactly which slice accounts for the entire observed shortfall at the default threshold.

单轴模型一百九十二次中答对一百四十二次，错五十次。单理由漏拒率乘九十六也得到五十。这就定位了默认阈值下全部损失来自哪一组。

## 19. Distinguish two ranks · 分清两个问题

[reference.json · 10](reference.json#L10)

Two singular values near one tell us the two fitted changes span a plane at this tolerance. The two axis reconstruction also recovers all decisions in the held out sample. Neither observation establishes how many dimensions a different classifier would need to act on those cases. We can test that distinction with a much smaller change.

两个奇异值接近一，说明差分在此容差下张成平面。双轴投影也恢复了所有留出决定。但这两点无法确定换个分类器需要多少维。接下来只改一个细节来检验区别。

## 20. Recalibrate the threshold · 重新选择阈值

[solution.py · 64](solution.py#L64)

Keep the pooled direction fixed. Form a grid of ninety one thresholds between five hundredths and ninety five hundredths. Score every threshold exclusively on training scenes and use the first maximizer. We need that tie rule because different thresholds can classify exactly the same training records while disagreeing on a new one.

固定单轴，在零点零五到零点九五之间取九十一个阈值。只在训练情景评分，取最早出现的最高分。并列处理很重要，两个阈值可能在训练集完全一致，在新记录上却不一致。

## 21. Recover most decisions · 取回大部分准确率

[reference.json · 2](reference.json#L2)

The selected threshold is about zero point two one. Apply it once to the reserved scenes. Accuracy rises to roughly ninety eight point four percent. All single reason records now receive the intended abstention. The remaining three errors are public records. Recalibration exchanged one kind of error for another, a trade worth making explicit.

选择的阈值约为零点二一。留出准确率升至约百分之九十八点四。单理由记录全部得到预期拒答，剩下三次都是公开记录误拒。校准改变了错误类型，值得明确报告。

## 22. Shift the query mix · 改变查询构成

[reference.json · 5](reference.json#L5)

Suppose public complete requests form ninety percent of a new workload. Hold their conditional error rate fixed at three in forty eight. In ten thousand future requests, nine thousand would come from that group. The expected count of public false refusals becomes five hundred and sixty two and a half. Explain why a fractional expectation is legitimate.

设新工作中九成是公开完整请求，其条件错误率维持四十八分之三。一万次里九千次来自这组，公开误拒期望数为五百六十二点五。解释期望为何可以有小数。

## 23. Resample paired scenes · 设计配对复查

[test_project.py · 43](test_project.py#L43)

For an uncertainty check, compute the difference in accuracy between the recalibrated and two axis policies inside each scene. Draw forty eight scene identifiers with replacement and average those differences. Repeat with a fixed seed. Keep all four versions together. This describes test sampling variation conditional on the directions and threshold you already fitted.

在每个情景中比较重新校准的单轴和双轴准确率。有放回抽四十八个情景，求差的均值。固定种子重复，每次把四个版本放在一起。这估计已拟合方向和阈值下的测试抽样波动。

## 24. State a falsifiable claim · 写出可推翻的结论

[solution.py · 58](solution.py#L58)

Finish by proposing an experiment on a new set of fictional archives. Hold entire templates out, record each state at the same token position, and compare matched dimensions with a shared calibration budget. Specify which accuracy and public error margins would make you withdraw the claim that a second direction adds useful information. Write those margins before collecting results.

最后设计新一批虚构档案实验。整套模板留出，在同一词元位置记录状态，给不同维数相同的校准预算。预先写明准确率和公开误拒率达到什么界限，就撤回第二条方向提供有用信息的说法。
