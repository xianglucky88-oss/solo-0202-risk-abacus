# 独立伯努利事件超额概率与干预评估

使用者是需要对有限独立事件集合做精确容量预估和反事实分析的风险建模开发者。

概率使用精确有理数，输入支持整数、`Fraction` 和可解析的字符串。事件 ID 唯一，计数可含确定发生和确定不发生的项。容量 c 的超额定义为 `N > c`，预期溢出为 `E[max(N-c, 0)]`。版本以持久平衡卷积树表示，稠密分布和精确分母规模可能增长，适用于有界事件集合。

## 核心实体

事件身份、有理概率、伯努利因子、卷积节点、计数质量、预测快照、容量阈值、条件观测、干预候选。

## 工作流合同

| 入口 | 正常行为 | 边界或失败 |
| --- | --- | --- |
| `riskabacus.snapshot:compile` | 有理数质量从零到事件数逐项精确并与顺序对照一致 | 概率和身份非法则拒绝编译 |
| `riskabacus.allocation:minimum` | 找到第一个满足尾概率约束的整数容量 | 罕见概率不得被舍入为零 |
| `riskabacus.attribution:given_exceedance` | 从移除事件的分布得到尾部影响及给定尾部的事件概率 | 零质量条件无可定义后验 |
| `riskabacus.revisions:revise` | 局部概率更新并复用未受影响子树 | 原快照不得随修订改变 |
| `riskabacus.scenario:select` | 先比较超额概率再比较预期超额 | 无候选无法作出决策 |
| `riskabacus.audit:verify` | 小规模枚举与卷积、矩及累计概率一致 | 任何非零 CDF 残差需要被暴露 |
| `riskabacus.aggregate:merge` | 分组编译不改变统一计数质量 | 重复事件 ID 不得重复计数 |
| `riskabacus.condition:observed` | 条件律与观测事件概率一同交付 | 不可能的已知结果显式拒绝 |
| `riskabacus.influence:slope` | 在固定容量下有限的概率移动与边际一致 | 原事件预测保持不变 |
| `riskabacus.moments:summary` | 从事件参数与计数质量分别得到精确的矩 | 均值方差偏差暴露事件重复或卷积错误 |

## 模块职责

| 源文件 | 职责 | 入口或实体 |
| --- | --- | --- |
| `riskabacus/__init__.py` | Exact law and threshold analysis for independent heterogeneous risks. | `Event`, `compile`, `measure`, `minimum`, `revise` |
| `riskabacus/aggregate.py` | Combine independent catalogs, guarding against double-identified events. | `merge` |
| `riskabacus/allocation.py` | Choose and verify the least capacity at a given risk target. | `minimum` |
| `riskabacus/attribution.py` | Compute an event's conditional occurrence probability on exceedance. | `given_exceedance` |
| `riskabacus/audit.py` | Validate count support, normalization, moments and optionally the full reference law. | `verify` |
| `riskabacus/calibration.py` | Compare a vector of supplied count masses to a canonical nominal risk law. | `max_cdf_error` |
| `riskabacus/catalog.py` | Normalize event order and reject duplicate identities. | `ordered` |
| `riskabacus/compare.py` | Quantify law changes and largest inclusive-CDF displacement. | `delta` |
| `riskabacus/condition.py` | Condition the count law on observed named events and shift successes. | `observed` |
| `riskabacus/cumulative.py` | Compute inclusive cumulative mass without a floating complement. | `inclusive` |
| `riskabacus/demo.py` | Run qualified-count examples, including exact rare and deterministic events. | `run` |
| `riskabacus/distribution.py` | Read exact probabilities over the finite count support. | `mass`, `masses` |
| `riskabacus/event.py` | Bind one independent Bernoulli factor to a stable event identity. | `Event` |
| `riskabacus/exclude.py` | Recombine only the sibling factors of a withheld event. | `without` |
| `riskabacus/factors.py` | Map one event to its two possible count masses. | `bernoulli` |
| `riskabacus/fold.py` | Compile the distribution by one-factor updates for constrained callers. | `sequential` |
| `riskabacus/influence.py` | Derive exact first-order tail sensitivity from the withheld event law. | `slope` |
| `riskabacus/intervention.py` | Project the exact single-event change without rebuilding the catalog. | `projected` |
| `riskabacus/moments.py` | Calculate exact count expectation and variance independently of enumeration. | `summary` |
| `riskabacus/ordering.py` | Rank the exact benefit of forcing each named event absent. | `ranking` |
| `riskabacus/polynomial.py` | Compose exact count distributions by convolution. | `multiply` |
| `riskabacus/probability.py` | Convert exact probability inputs and reject implicit floating rounding. | `exact` |
| `riskabacus/quantile.py` | Find the smallest nonnegative capacity satisfying a tail limit. | `capacity` |
| `riskabacus/reference.py` | Enumerate outcomes without using the convolution tree. | `enumerate_law` |
| `riskabacus/replace.py` | Recompute a path in the immutable convolution tree. | `leaf` |
| `riskabacus/revisions.py` | Apply probability replacements after validating the entire revision. | `revise` |
| `riskabacus/risk.py` | Produce a paired exceedance and severity reading. | `Risk`, `measure` |
| `riskabacus/scenario.py` | Evaluate explicit potential revisions against a fixed capacity. | `select` |
| `riskabacus/snapshot.py` | Expose a canonical immutable name index and distribution root. | `Snapshot`, `compile` |
| `riskabacus/stockout.py` | Score ordered spare-parts depletion/censorship, per-category log-odds gradients and holdout survival. | `Window`, `Arrival`, `Withdrawal`, `Engine`, `train_batch`, `holdout_survival` |
| `riskabacus/stoploss.py` | Compute expected excess counts above a nonnegative quota. | `excess` |
| `riskabacus/support.py` | Report the smallest and largest count with positive probability. | `endpoints` |
| `riskabacus/tails.py` | Compute exceedance probabilities directly from their support. | `exceed` |
| `riskabacus/tree.py` | Build an immutable convolution tree over canonical event positions. | `Node`, `join`, `build` |

## 验证边界

本项目按 README 的本地命令验证输入、核心计算以及有限参考样例。完整测试套件延后建设。

## 新增工作流

- `joint_revision` 验证联合路径复制。批量修订复用未变子树并保持精确计数律。无效编辑时旧版本可继续验证。
- `scenario_reuse` 验证条件情景子树复用。共享阈值摘要并稳定排序，观测冲突单列。缓存开关不改变精确结果。
- `stockout` 验证备件窗的首穿与删失训练、共享对数赔率偏移梯度和留验存活。同班先后可改变首穿班次；固定概率事件（0/1）不参数化；零支持观测给出真零和无穷批损失且无梯度；缺件窗单列；无齐全窗时无有效批次。两种整窗分配用同版完整输入核对。小批每窗至多八个随机到货，直接枚举联合伯努利律并在对数空间稳定求值。
