# Large-Pool Factor Clustering

简体中文 | [English](README.en.md)

`skill-large-pool-factor-clustering` 是面向较大候选因子池的训练期治理与批量聚类入口。它冻结候选 manifest，审计股票面板或预计算曲线的覆盖与缺失，要求显式批准排除，按声明内存预算执行资源预检，并将多个方法和簇数的结果写入统一可审计目录。

## 适用边界

- 适合数百个候选因子的批量去冗余、资源评估和方法对比。
- 它是资源治理与调度层，不会把层次聚类、Spectral 或 K-Medoids 自动变成流式算法。
- 不允许为了适配资源静默抽样因子、截断日期、排除失败候选或替换算法。
- Train 可以决定曲线、聚类和代表；Valid/OOS 不得参与预处理、预算绕过、方法选择或参数调整。

## 整体流程

```mermaid
flowchart LR
 A[冻结 manifest] --> B{输入模式}
 B -->|panel| C[成熟收益 + 每日横截面曲线]
 B -->|curves| D[读取预计算 IC/spread]
 C --> E[覆盖、缺失与候选审计]
 D --> E
 E --> F{是否存在排除}
 F -->|未授权| G[写审计并失败]
 F -->|已授权或无排除| H[方法选择 + 内存预算预检]
 H --> I[逐方法 / 逐 K 拟合]
 I --> J[真实代表因子]
 J --> K[method/k_K 标准产物与收据]
```

## 两种输入模式

### 1. 预计算曲线模式

使用 `--curves`，输入为 CSV/Parquet 长表：

| 列 | 必需 | 含义 |
|---|---:|---|
| `date` | 是 | 曲线日期 |
| `factor` | 是 | manifest 中的因子 ID |
| `ic` | 是 | 每日 IC |
| `layer_spread` | 是 | 每日多空层收益差 |
| `layer_N` | 否 | 分层收益 |

### 2. 股票面板模式

使用 `--panel`，输入为宽表：

| 列 | 必需 | 含义 |
|---|---:|---|
| `date` | 是 | 因子形成日期 |
| `ticker` | 是 | 标的 ID |
| manifest 因子列 | 是 | 每只股票的因子值 |
| `forward_return` | 是 | 前瞻收益 |
| `return_end_date` | 是 | 前瞻收益结束日期 |

有限前瞻收益只有满足以下条件才可进入 Train：

```text
formation_date < return_end_date <= train_end
```

每个日期和因子使用有限的信号—收益配对计算 Pearson IC；股票按因子值稳定排序后分为 10 层，`layer_spread` 为最高层减最低层。原始股票面板不填补缺失值。

两种模式都必须提供 JSON manifest，候选因子不能与 `date`、`ticker`、`forward_return` 或 `return_end_date` 冲突。

## 候选审计与排除授权

运行时记录：

- manifest 候选数量与稳定顺序；
- 每日股票数、有限因子值数和成熟收益数；
- 每个因子的可用配对、日期覆盖率和缺失比例；
- 曲线缺失、常量、未出现和填补数量；
- 高缺失标记及具体失败原因。

默认情况下，只要任一 manifest 因子未通过 Train 审计，程序就写出 `factor_curve_audit.csv` 后停止。只有显式提供：

```text
--allow-exclusions
```

才允许对通过审计的子集继续聚类。该授权、被排除因子和原因都会进入后续审计。

## 可选聚类方法

必须明确重复传入 `--method`，或显式使用 `--all-methods`：

| 方法 | 主要几何 | 主要资源边界 |
|---|---|---|
| `average_linkage` | 相关距离平均链接 | 稠密两两距离 |
| `complete_linkage` | 相关距离最远链接 | 稠密两两距离 |
| `ward` | 标准化曲线欧氏空间 | 层次树通常为平方规模 |
| `spectral` | RBF affinity 谱聚类 | 距离、affinity 和谱分解 |
| `greedy_kmedoids` | 相关距离上的真实 medoid | 稠密距离矩阵 |

程序不会在缺省情况下自动运行全部方法，避免一次误操作启动多套稠密计算。

## 资源预算预检

`--memory-budget-mib` 为必需参数。对 N 个通过审计的因子：

```text
pairwise_bytes = 8 * N^2
estimated_minimum_bytes
  = curve_array_bytes + multiplier(method) * pairwise_bytes
```

| 方法 | multiplier |
|---|---:|
| Average / Complete | 2 |
| Ward | 1 |
| Spectral | 3 |
| Greedy K-Medoids | 2 |

`resource_preflight.json` 在拟合前保存每个方法的因子数、日期数、曲线字节、两两矩阵字节、倍率、估算值、预算和通过状态。任何方法超预算时，全部拟合停止。

该估算覆盖主要 NumPy 数组，不包含 Python 对象、SciPy/BLAS 工作区、内存分配器和进程峰值 RSS，因此是透明的保守门槛而不是操作系统级保证。

## 代表因子

每个成功方法、每个 K 都从原始候选中选择真实代表：

```text
selection_score = 0.80 * robust_train_quality + 0.20 * cluster_centrality
```

Greedy K-Medoids 使用实际 BUILD medoid；其他方法使用质量与对应几何中心性。不会向下游传递 PCA 成分、谱向量或合成质心作为因子。

## 参数

| 参数 | 含义 |
|---|---|
| `--panel / --curves` | 二选一输入源 |
| `--manifest` | 必需的冻结候选清单 |
| `--method` | 可重复传入的明确方法 |
| `--all-methods` | 显式运行全部五种方法 |
| `--n-clusters` | 可重复传入的目标 K |
| `--memory-budget-mib` | 主要数组预算门槛 |
| `--allow-exclusions` | 明确授权排除失败候选 |
| `--impute-missing` | 仅曲线层的 Train 中位数填补 |
| `--high-missing-fraction` | 高缺失标记阈值，默认 0.20 |
| `--min-cross-section` | Panel 模式最小横截面 |
| `--gamma` | Spectral 方法 RBF 参数 |
| `--random-state` | 复现种子 |

## 输出目录

```text
output/
├── resource_preflight.json
└── <method>/
    └── k_<K>/
        ├── ranked_factor_set.json
        ├── cluster_assignments.csv
        ├── selected_factors.json
        ├── factor_curve_audit.csv
        ├── method_metadata.json
        ├── audit_receipt.json
        ├── factor_order.json
        └── method-specific arrays
```

Panel 模式还输出每日横截面和因子覆盖审计。每个 `ranked_factor_set.json` 都采用 QuantSkills `ranked-factor-set` 1.0.0 Profile。

## 失败策略

以下情况明确停止：

- manifest 缺失、重复或与输入不一致；
- 重复 `(date,ticker)` 或 `(date,factor)`；
- 前瞻收益时间无效或 Train 内无成熟收益；
- 存在未授权排除；
- 方法未显式选择；
- 预算非正、非有限或预检超限；
- K、gamma、距离或聚类产物非法；
- 输出目录非空或位于 Skill 源目录。

## 复杂度与限制

- 曲线数组至少需要 `O(NT)` 内存。
- 多数方法仍需要 `O(N²)` 内存，Spectral 还需要谱分解。
- 资源预检只估算主要数组，实际峰值可能更高。
- 批量比较多个方法和 K 会线性增加运行次数和产物数量。
- 大规模运行的可行性依赖机器内存、数值库和候选曲线长度。

完整输入、预算和实现说明见 [算法说明](references/algorithm.md)。

## 研究披露

- 数据来源：仅使用公开、用户提供或已获授权的数据，并记录来源与哈希。
- 假设：披露股票池、时间语义、收益期限、缺失处理、排除授权和预算估算边界。
- 参数：保存所有方法、K、阈值、种子、时间边界、预算和预处理。
- 限制：披露资源估算误差、平方复杂度、样本依赖和未测试环境。
- 风险边界：仅用于量化研究与教育，不构成投资建议、收益保证或生产批准。

## 可运行实现

预计算曲线：

```bash
python -m pip install -r requirements.txt
python scripts/run_large_pool.py \
  --curves /path/to/train_curves.parquet \
  --manifest /path/to/factors.json \
  --method average_linkage \
  --method greedy_kmedoids \
  --n-clusters 20 \
  --memory-budget-mib 2048 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31
```

股票面板：

```bash
python scripts/run_large_pool.py \
  --panel /path/to/train_panel.parquet \
  --manifest /path/to/factors.json \
  --method ward \
  --n-clusters 20 \
  --memory-budget-mib 2048 \
  --min-cross-section 20 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31
```

## 入口与状态

- `SKILL.md`：权威 Skill 指令与 QuantSkills frontmatter。
- `references/algorithm.md`：输入模式、排除授权、资源公式和方法边界。
- `references/protocol.md`：时间边界、输入审计和输出验收。
- `scripts/README.md`：CLI 快速参考。
- Catalog：`02.factor-selection`
- Workflow：`factor-screening`
- Validation：`runnable`
- License：`GPL-3.0-only`

