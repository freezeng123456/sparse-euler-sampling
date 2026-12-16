# 01 `sparse-euler-sampling` v5.1 实测报告

## 运行环境
- 独立虚拟环境：`$GEMINI_WORKSPACE_DIR/v5_venv`（Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1）
- 单线程 BLAS：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1`
- 总耗时：`2.256 s`（实测数据见 `results.json`）

## 红队测试（`red_team_v5`）
- **POT-PWM 重尾/轻尾检验**：
  - 重尾情形：`xi_hat = 0.5976`, `sigma_hat = 2.7032`, `threshold = 3.1188`（400 个超阈值样本），正确判定 `finite_var_safe = 0.0`（拒绝有限方差假设）。
  - 轻尾情形：`xi_hat = -0.1361`, `sigma_hat = 0.4804`, `threshold = 1.6733`（400 个超阈值样本），正确判定 `finite_var_safe = 1.0`。
- **不连续指示函数（`discontinuous_indicator`）**：
  - 实测估计值 `0.4737 ± 0.0337`，经验速率 `beta_hat = 0.3795`，速率守卫准确触发（`guard_passed = false`），自动切换至 `Truncated_MLMC_RateGuard`。

## 基准测试（`benchmarks`）
| 算例 | 估计值 / 指标 | 标准误 / 统计 | 关键诊断 | 耗时 (s) |
| :--- | :---: | :---: | :--- | :---: |
| `clark_cameron_call` | `0.2504` | `0.0107` | `beta_hat = 1.4209`, `xi_pot_pwm = 0.0366`, `richardson_admitted = false` (`Antithetic_Milstein_RG_v51`) | `0.296` |
| `chain_tanh_20d` | `0.2643` | `0.0039` | `beta_hat = 3.1812`, `xi_pot_pwm = -0.2097` | `0.098` |
| `module_c_coupled_pava` | 均值 `-0.0423` | 标准差 `0.6435` | `beta_hat = 1.9353`, `xi_pot_pwm = 0.0840`, `base_steps_coupled = 64`, `sqrt_dt0_over_h = 0.8333` | `1.796` |
| `ou_20d_exact` | `mean_norm_sq = 4.5262` | — | 精确 OU 转移基准 | `0.010` |
