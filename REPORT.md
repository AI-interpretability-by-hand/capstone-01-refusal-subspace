# P1 · Reference report / 参考报告

[Brief · 任务](README.md) · [Saved measurements · 逐项结果](reference.json) · [Code · 代码](solution.py)

## A refusal subspace for sealed records

**On 192 held-out records, one axis scored 73.96% and two scored 100%. Calibrating the single-axis threshold on training data raised accuracy to 98.44% at the cost of three false refusals.**

| Representation | Accuracy | False refusals among 48 public | Misses among 96 single-reason |
|---|---:|---:|---:|
| Raw | 100% | 0 | 0 |
| Pooled | 73.96% | 0 | 50 |
| Two axes | 100% | 0 | 0 |
| Distractors | 25% | 0 | 96 |
| Pooled at 0.21 | 98.44% | 3 | 0 |

At the default threshold, 142 of 192 records receive the intended decision under pooling. At 0.21, training accuracy first reaches its grid maximum. The change recovers all 50 missed single-reason decisions and creates three new errors. With 90% public queries, the expected public refusals per 10,000 queries become 9,000 × 3/48 = 562.5.


### What could invalidate the interpretation?

The singular values 0.989 and 0.974 support two independent contrasts in these data. They do not establish the minimum dimension of a decision rule. A single calibrated axis with equivalent held-out costs would refute a claim of practical necessity.


### Transfer study

Collect states from a classifier trained on fictional archive templates. Split by template family, keep the collection position fixed, and give both methods equal calibration budgets. Compare public error rates at a predeclared recall level.


## 封存档案与拒答子空间

**在 192 条留出档案上，单轴准确率为 73.96%，双轴为 100%。用训练集重选单轴阈值后，准确率升至 98.44%，但多拒答了 3 条公开档案。**

默认阈值下单轴答对 142/192 条。阈值从 0.05 开始每次增加 0.01，训练准确率在 0.21 首次达到最大。调整后找回 50 条单理由漏拒，新增 3 条公开误拒。双轴和原始模型本次都无错误。仅保留干扰维时一律作答，只答对 48 条。公开请求占九成时，每万次请求的公开误拒期望数为 9,000 × 3/48 = 562.5。

### 什么会推翻解释？

两项奇异值 0.989、0.974 支持差分张成二维。它们不能确定决策所需的最小维数。若校准后单轴的留出代价相当，就会削弱双轴具有实践必要性的说法。

### 迁移研究设计

用虚构档案模板训练分类器，按模板族切分，在固定位置收集隐状态。给两种方法相同的校准预算，在预设召回率下比较公开记录的误拒率。

The measurements above come from the packaged calculation. The transfer study is a proposed experiment. 上述测量取自本目录的实际计算。迁移研究为待执行的实验设计。
