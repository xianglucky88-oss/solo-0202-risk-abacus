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
