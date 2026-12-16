# sparse-euler-sampling — v6.1 验收与基线对比报告

## 1. 验收范围与冻结约束

- **算法冻结**：未修改 `v6_experiments/improved_algo.py`、`v5_experiments/` 及仓库根目录原有代码。
- **门槛冻结**：完整保留 `v6_experiments/benchmark.py` 原有全部 29 条冻结断言条件与数值门槛，改为非中止记录模式，完整写入 `v6_experiments/results.json`。
- **运行环境**：单线程 BLAS（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1`），同随机种子、同算例、同预算。

## 2. 原问题对齐与多观测时刻联合分布核查

- **仓库 README 原问题**：稀疏观测时刻 Euler 链抽样（3D 有界漂移，在多个稀疏观测时刻同步抽取联合分布，而不必逐时间步评估漂移）。
- **对齐结论**：已漂移（`v5.1` 与冻结 `v6.1` 均转向 CEV/Clark-Cameron MLMC + Richardson + PAVA，未提供多观测时刻联合分布抽样接口）。
- **冻结 v6.1 门槛通过情况**：29 / 29
- **新增原问题与基线审计通过情况**：4 / 12

### 多观测时刻 12D 联合分布对比（`Revolve`，总步数 $N=16384$，观测时刻 $t \in \{0.25, 0.50, 0.75, 1.00\}$）

以密集 Euler 链（$M_{\text{ref}}=1024$ 条轨迹，每条 $16384$ 次漂移调用）为联合分布参考，对比原仓精确稀疏抽样器 `outputs/SparseReplication/rebuilt.py`（$M=256$ 条）、4 步粗节点基线 `sparse_knot_baseline`（$M=256$ 条）与冻结 `v6.1`：

| 方法 | 均值漂移调用/轨迹 | 12D 联合均值 L2 误差 | 12×12 联合协方差 Fro 误差 | 跨时刻协方差 Fro 误差 | 12 维最大边际 KS (最小 p) | 12 维最大增量 KS (最小 p) | 12D 能量距离 (置换 p) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原仓 `rebuilt.py` | 234.7 | 0.1365 | 0.6189 | 0.5148 | 0.0840 (0.108) | 0.0840 (0.108) | 0.0000 (1.000) |
| 4 步粗节点基线 | 4 | 0.1477 | 0.6088 | 0.5030 | 0.0879 (0.082) | 0.1006 (0.030) | 0.0000 (1.000) |
| 冻结 `v6.1` | 不支持 | — | — | — | — | — | 未实现（原问题漂移） |

分时刻边际误差明细（均值 L2 / 3×3 协方差 Fro）：

| 观测时刻 | 原仓 `rebuilt.py`（均值 L2 / 协方差 Fro） | 4 步粗节点基线（均值 L2 / 协方差 Fro） |
| --- | --- | --- |
| `t=0.25` | 0.0556 / 0.0519 | 0.0099 / 0.0514 |
| `t=0.50` | 0.0589 / 0.1474 | 0.0881 / 0.1611 |
| `t=0.75` | 0.0497 / 0.2374 | 0.0894 / 0.2165 |
| `t=1.00` | 0.0980 / 0.1931 | 0.0772 / 0.2053 |


### 2048 步同四时刻实际耗时对比（`Revolve`，L=1.0，H=2.0，$M=64$ 条轨迹，单线程 BLAS）

| 方法 | 一次性建库/编译耗时 (ms) | 64 轨迹抽样总耗时 (ms) | 单轨迹耗时 (ms) | 均值漂移调用/轨迹 |
| --- | ---: | ---: | ---: | ---: |
| C 反射法 (`leap.py`) | 584.52 | 12.28 | 0.192 | 53.3 |
| 逐步 Euler（64 轨迹向量化） | 0.00 | 21.32 | 0.333 | 2048.0 |
| 逐步 Euler（逐轨迹标量循环） | 0.00 | 161.85 | 2.529 | 2048.0 |
| 重建稀疏采样器 (`rebuilt.py`) | 0.02 | 298.39 | 4.662 | 152.8 |
| 旧稀疏采样器 (`original.py`) | 0.01 | 1284.94 | 20.077 | 153.0 |

## 3. 原问题与基线审计逐项核查表

| 检查项 | 类别 | 门槛 | 实测结果 | 状态 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `original_problem_alignment` | original_problem | 冻结 v6.1 须直接支持原问题（3D 稀疏观测时刻精确 Euler 链抽样） | {"aligned": false, "matched_v6": [], "v6_export_count": 29} | **失败** | v5.1 与冻结 v6.1 均已漂移至 CEV/Clark-Cameron MLMC + Richardson + PAVA，未实现 3D 多观测时刻联合分布精确 Euler 链抽样器。 |
| `v6_original_joint_law_coverage` | original_problem_joint_law | 冻结 v6.1 可对 4 个稀疏观测时刻 (12D) 联合分布抽样并通过双样本检验 | not_implemented | **失败** | 冻结 v6.1 未实现多观测时刻联合分布抽样接口，无法参与 12D 联合分布检验。 |
| `original_rebuilt_joint_law_match` | original_problem_joint_law | 原仓 rebuilt 12D 联合分布能量距离 p>=0.01 且 12 维边际最小 KS p>=0.001 且均值漂移调用<1000 | {"energy_dist": 0.0, "energy_p": 1.0, "max_ks_12d": 0.083984375, "min_ks_p": 0.10751643503239235, "cross_time_cov_fro... | **通过** | rebuilt 12D E=0.0000(p=1.000), cross_cov=0.515, calls=234.7/16384 vs sparse_knot E=0.0000(p=1.000) |
| `cc_v6_vs_antithetic_mlmc` | clark_cameron | v6.1 RMSE <= 标准未外推 Antithetic MLMC | {"v6": 0.1599635398294635, "mlmc": 0.007396178228064784} | **失败** | v6=0.15996 vs MLMC=0.00740 |
| `cc_v6_vs_fine_mc` | clark_cameron | v6.1 RMSE < 等预算细网格 Euler MC | {"v6": 0.1599635398294635, "mc": 0.011073724854821887} | **失败** | v6=0.15996 vs MC=0.01107 |
| `cc_v6_vs_v5` | clark_cameron | v6.1 RMSE <= 旧版 v5.1 | {"v6": 0.1599635398294635, "v5": null, "v5_err": "TypeError: __init__() missing 1 required positional argument: 'nois... | **失败** | v6=0.15996 vs v5=None |
| `cev_v6_smooth_vs_unsmoothed` | cev_digital | 条件平滑 SE < 未平滑消融 SE | {"smooth_se": 0.0003775966354985884, "unsmoothed_se": 0.0022109490950655143} | **通过** | smooth=0.00038 vs unsmoothed=0.00221 |
| `cev_v6_vs_fine_mc_se` | cev_digital | v6.1 平滑 MLMC SE < 等预算细网格 MC SE | {"v6_se": 0.0003775966354985884, "mc_se": 0.0} | **失败** | v6=0.00038 vs MC=0.00000 |
| `cev_v6_unbiased_vs_mc` | cev_digital | 与细网格 MC 一致性 \|z\| <= 3.0 | {"z": 2527.315916578061, "v6": -0.0030765624411930857, "mc": 0.951229424500714} | **失败** | \|z\|=2527.316 |
| `pava_v6_accuracy_vs_scipy` | pava_20k | 加权 L2 误差 <= 1e-10 且单调性违背 <= 1e-12 | {"l2": 0.0, "mono_viol": 0.0} | **通过** | L2=0.00e+00 |
| `pava_v6_speed_vs_scipy` | pava_20k | v6.1 耗时 <= scipy.optimize.isotonic_regression | {"v6_s": 0.00035995899999985426, "scipy_s": 0.00016595800000018812} | **失败** | v6=0.36ms vs scipy=0.17ms |
| `pava_v6_speed_vs_v5` | pava_20k | v6.1 耗时 <= 旧版 v5.1 | {"v6_s": 0.00035995899999985426, "v5_s": 0.01677354200000014} | **通过** | v6=0.36ms vs v5=16.77ms |

## 4. 失败与退化清单

- **冻结 v6.1 门槛**：全部 29 次断言检查均通过，但需结合下述原问题对齐与外部强基线对比结果客观看待。
- **原问题对齐 / 旧版对比 / 强基线对比失败（8 项）**：
  - `original_problem_alignment`（original_problem）：门槛 `冻结 v6.1 须直接支持原问题（3D 稀疏观测时刻精确 Euler 链抽样）`，实测 `{"aligned": false, "matched_v6": [], "v6_export_count": 29}`，说明：v5.1 与冻结 v6.1 均已漂移至 CEV/Clark-Cameron MLMC + Richardson + PAVA，未实现 3D 多观测时刻联合分布精确 Euler 链抽样器。
  - `v6_original_joint_law_coverage`（original_problem_joint_law）：门槛 `冻结 v6.1 可对 4 个稀疏观测时刻 (12D) 联合分布抽样并通过双样本检验`，实测 `not_implemented`，说明：冻结 v6.1 未实现多观测时刻联合分布抽样接口，无法参与 12D 联合分布检验。
  - `cc_v6_vs_antithetic_mlmc`（clark_cameron）：门槛 `v6.1 RMSE <= 标准未外推 Antithetic MLMC`，实测 `{"v6": 0.1599635398294635, "mlmc": 0.007396178228064784}`，说明：v6=0.15996 vs MLMC=0.00740
  - `cc_v6_vs_fine_mc`（clark_cameron）：门槛 `v6.1 RMSE < 等预算细网格 Euler MC`，实测 `{"v6": 0.1599635398294635, "mc": 0.011073724854821887}`，说明：v6=0.15996 vs MC=0.01107
  - `cc_v6_vs_v5`（clark_cameron）：门槛 `v6.1 RMSE <= 旧版 v5.1`，实测 `{"v6": 0.1599635398294635, "v5": null, "v5_err": "TypeError: __init__() missing 1 required positional argument: 'nois...`，说明：v6=0.15996 vs v5=None
  - `cev_v6_vs_fine_mc_se`（cev_digital）：门槛 `v6.1 平滑 MLMC SE < 等预算细网格 MC SE`，实测 `{"v6_se": 0.0003775966354985884, "mc_se": 0.0}`，说明：v6=0.00038 vs MC=0.00000
  - `cev_v6_unbiased_vs_mc`（cev_digital）：门槛 `与细网格 MC 一致性 |z| <= 3.0`，实测 `{"z": 2527.315916578061, "v6": -0.0030765624411930857, "mc": 0.951229424500714}`，说明：|z|=2527.316
  - `pava_v6_speed_vs_scipy`（pava_20k）：门槛 `v6.1 耗时 <= scipy.optimize.isotonic_regression`，实测 `{"v6_s": 0.00035995899999985426, "scipy_s": 0.00016595800000018812}`，说明：v6=0.36ms vs scipy=0.17ms

## 5. 原始数据索引

- 完整结构化对比数据与全部冻结断言记录见同目录 `results.json`（字段：`frozen_v6_checks`、`original_baseline_audit`、`verification_summary`）。
- 审计脚本见同目录 `original_baseline_audit.py`，主验收入口见 `benchmark.py`。
