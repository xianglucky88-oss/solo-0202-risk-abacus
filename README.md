# solo-0202-risk-abacus

独立伯努利事件超额概率与干预评估。由独立且不同概率的事件名册计算计数分布、超标概率和单项干预收益。

## 运行

在项目根目录使用 Python 3.11.2。只依赖标准库，无需安装步骤。

```sh
python3 -m compileall -q riskabacus
python3 -m riskabacus.demo law
```

## 调用示例

```python
from fractions import Fraction
from riskabacus import Event, compile, measure, revise

base = compile((Event('alpha', '1/2'), Event('beta', '1/3')))
assert measure(base, 1).exceedance == Fraction(1, 6)
strict = revise(base, {'beta': 0})
assert measure(strict, 1).exceedance == 0
```

## 输入和运行边界

概率使用精确有理数，输入支持整数、`Fraction` 和可解析的字符串。事件 ID 唯一，计数可含确定发生和确定不发生的项。容量 c 的超额定义为 `N > c`，预期溢出为 `E[max(N-c, 0)]`。版本以持久平衡卷积树表示，稠密分布和精确分母规模可能增长，适用于有界事件集合。

## 工作流验证

| 命令 | 预期行为 |
| --- | --- |
| `python3 -m riskabacus.demo law` | 有理数质量从零到事件数逐项精确并与顺序对照一致 |
| `python3 -m riskabacus.demo tail` | 找到第一个满足尾概率约束的整数容量 |
| `python3 -m riskabacus.demo attribution` | 从移除事件的分布得到尾部影响及给定尾部的事件概率 |
| `python3 -m riskabacus.demo updates` | 局部概率更新并复用未受影响子树 |
| `python3 -m riskabacus.demo policy` | 先比较超额概率再比较预期超额 |
| `python3 -m riskabacus.demo audit` | 小规模枚举与卷积、矩及累计概率一致 |
| `python3 -m riskabacus.demo merge` | 分组编译不改变统一计数质量 |
| `python3 -m riskabacus.demo condition` | 条件律与观测事件概率一同交付 |
| `python3 -m riskabacus.demo sensitivity` | 在固定容量下有限的概率移动与边际一致 |
| `python3 -m riskabacus.demo moments` | 从事件参数与计数质量分别得到精确的矩 |

每个命令以固定输入执行实际入口并检查结果，成功打印 `PASS`。目前以运行样例和算法参考器验证，完整测试套件延后建设。

## 联合修订与条件情景评估

`revise` 先校验整批修改，再合并受影响的树路径。共用祖先在一次修订中只卷积一次，原快照可继续查询。`score_options` 在同一快照、容量和观测条件下比较多组修订。评估复用各候选共享的子树摘要，仅保留阈值需要的低阶质量系数，结合精确均值计算预期溢出。观测概率为零的方案单列。缓存条目上限可配置，工作量回执会给出计算、复用和卷积次数。

```python
from fractions import Fraction
from riskabacus import Event, compile, score_options

base = compile((Event('observed', '1/2'), Event('load', '1/3')))
result = score_options(
    base, 1, {'keep': {}, 'incompatible': {'observed': 0}},
    outcomes={'observed': True},
)
assert result.ranked[0].risk.exceedance == Fraction(1, 3)
assert result.ranked[0].evidence == Fraction(1, 2)
assert result.impossible[0].name == 'incompatible'
```

情景按条件超额概率、条件预期溢出、名称排序，观测概率随各情景交付。缓存限于一次批次评估，下一次调用按传入快照、观测和容量重新建立。`cache_entries=0` 可关闭复用并对照结果。

| 命令 | 预期行为 |
| --- | --- |
| `python3 -m riskabacus.demo joint_revision` | 同批修改两片叶子，保留旧根并检查非法批次 |
| `python3 -m riskabacus.demo scenario_reuse` | 在固定观测下分离零概率情景，核对缓存开关的精确结果和工作量 |

## 成对当班名单告警校准

新增 `riskabacus.paired_calibration`（短路径 `riskabacus.paired`）核算两个当班名单的粗粒度现场报告：左侧告警更多（`left`，差 `D=L-R>0`）、右侧告警更多（`right`，`D<0`）或平手（`tie`，`D=0`）。同一 `window_id` 下按设备代号识别跨名单重复；重复设备的一次告警同时计入两侧，因此在差值 `D` 中抵消，但不会被当成两个独立设备。仅出现在一侧的设备相互独立，用带符号 Bernoulli 差分 DP 计算三类概率；反向伴随一次得到全部类别偏移的解析梯度。

版次参数中，设备 `i` 的基准概率为 `p_i`、类别为 `c(i)`，类别偏移为 `θ_c`：

```text
q_i = logistic(logit(p_i) + θ_{c(i)})
```

`p_i=0` 或 `p_i=1` 的固定端点设备保持原概率，且其类别偏移不产生梯度。批损失为所有齐全窗口的平均负对数似然：

```text
L(θ) = -(1/M) Σ_w log P_w(y_w | θ)
∂L/∂θ_c = -(1/M) Σ_w [1/P_w(y_w)] ∂P_w(y_w)/∂θ_c
```

输入支持集中式窗口或按端到达的回执；回执可使用 `window_id/side/complete/members`，也可使用每条窗口记录中的 `left/right` 完成标记。未知窗口、缺失一侧回执或完成标记为假的窗口进入 `incomplete_windows`，不进入均值。齐全但观测类别结构上不可达的窗口进入 `zero_support_window_ids`，整批结果为 `status="zero_support"`、`loss=+inf`、`gradients=None`。没有齐全窗口时返回 `status="no_valid_batch"`、`loss=None`、`gradients=None`。

```python
from riskabacus import evaluate_batch

result = evaluate_batch({
    "revision": "alarm-version-2026-12-12",
    "class_offsets": {"gateway": 0.25, "sensor": -0.10},
    "devices": {
        "GW-1": {"base_probability": "1/2", "class": "gateway"},
        "SN-1": {"base_probability": "1/3", "class": "sensor"},
    },
    "windows": [{
        "window_id": "shift-20261212-day-1",
        "observation": "left",
        "left": {"complete": True, "members": ["GW-1"]},
        "right": {"complete": True, "members": ["SN-1"]},
    }],
})

assert result.status == "valid"
loss = result.loss
gradients = result.gradients          # {"gateway": ..., "sensor": ...}
gradient_vector = result.gradient_vector  # 与 result.class_ids 对齐
```

回执重分可显式选择 `repartition="by_window"`（按窗口单遍分组）或 `"by_side"`（分别建立左右索引后连接）；两者与 `repartition="direct"` 的集中式核算给出相同的齐全/零支持窗口身份、损失和梯度。CLI 读取同一 JSON 结构并输出可读 JSON：

```sh
python3 -m riskabacus.paired_cli --input paired_batch.json --output paired_result.json
python3 -m riskabacus.paired_demo
python3 -m unittest -v tests.test_paired_calibration
python3 tools/acceptance_paired.py --windows 1000 --deadline-seconds 5
```

验收脚本包含全重合、无重合、固定概率端点、缺失回执、零支持、无有效批次、两种重分一致性、2^n 枚举参照和中心差分检查。默认代表性批次为每窗最多 20 个非固定设备、1000 个窗口，分别使用 5 类和 100 类；在当前容器中两种重分路径的端到端核算约为 0.08–0.10 秒/千窗，5000 窗约为 0.42–0.52 秒。数值测试要求生产 DP/伴随梯度与独立枚举路径恒等式一致到约 `1e-11`，满足 `max(1e-9, 1e-9·|reference|)` 的验收容差。

