# Conformal UQ for Fourier Neural Operators under Distribution Shift

ENM 5310 final project — Shihan Li, Yutong (Chris) Wu

**Research question.** For an FNO surrogate of 1D viscous Burgers, how does the function-level coverage of split conformal prediction degrade under *covariate shift* (rougher initial conditions, γ) versus *concept shift* (viscosity ν, horizon T)? How much coverage can weighted conformal prediction recover, and at what cost?

## 一、快速开始（本地 CPU，几分钟）

```bash
pip install -r requirements.txt
bash run_all.sh small          # 测试 → 生成数据 → 训练（20 epoch）→ 预测 → 评估
jupyter notebook notebooks/    # 依次打开 01 / 02 / 03
```

`small` 只用来确认 pipeline 能跑通，**它的数字不能写进报告**。

## 二、正式实验（GPU）

1. 把这个仓库 push 到 GitHub。
2. 在 Colab 里打开 `notebooks/00_colab_gpu.ipynb`，选 T4 GPU，填好仓库地址，然后从上到下运行。
   它会生成 `full` 数据、训练 3 seeds × (5 个 ensemble 成员 + 1 个 MC dropout 模型) = 18 个 FNO，并保存预测结果。
3. 下载 `preds_full.zip`，在本地项目根目录解压，然后运行：
   ```bash
   python scripts/run_eval.py --size full --ablations
   ```
4. 打开 notebooks，把第一个 cell 里的 `SIZE` 改成 `"full"`。

除训练外，所有步骤都在 CPU 上完成；预测结果已经存好，所以改评估代码或补实验时都不需要 GPU。
脚本会跳过已经存在的 checkpoint，Colab 断线后重新运行即可续跑。

## 三、目录结构

```
src/config.py        所有实验设置（ν/γ/T 的 shift 网格、数据量、训练超参、α、重复次数）
src/solver.py        GRF 采样、Burgers 求解器（pseudo-spectral + ETDRK4）、GRF 似然比的闭式解
src/fno.py           1D FNO（可选 dropout）
src/conformal.py     split / pointwise / weighted CP，指标计算，分类器密度比（纯 numpy）
src/analysis.py      汇总（先在 seed 内平均，再算 seed 间的 mean±std）和画图
scripts/make_data.py 生成数据            scripts/train.py   训练一个模型
scripts/predict.py   保存所有预测          scripts/run_eval.py 评估所有方法和消融（CPU）
tests/test_conformal.py  用已知答案的合成问题检查 conformal 代码（必须全部通过）
tests/fake_preds.py      生成假预测，用来调试评估部分（不要用于报告）
notebooks/00 Colab 训练 · 01 sanity checks · 02 主结果 · 03 failure analysis
```

## 四、实验设计要点（写报告和答辩时要能讲清楚）

**训练分布**：ν₀ = 0.02，γ₀ = 2，T₀ = 1，a ~ N(0, σ²(−Δ+τ²I)^(−γ))，N = 256（求解器在 512 点网格上计算，再下采样）。

**三种 shift 的性质不同**：
| shift | 改变了什么 | 类型 | weighted CP 是否适用 |
|---|---|---|---|
| γ（更粗糙的 IC） | 输入分布 μ | covariate shift | 理论上适用 |
| ν（粘性） | 算子 G 本身 | concept shift | 不适用：输入分布没变，真实似然比 ≡ 1，weighted CP 等于 split CP |
| T（时间） | 算子 G 本身 | concept shift | 同上 |

改变 γ 时会同时缩放 σ（`sigma_for_gamma`），使场的总方差不变。这样 γ 只控制粗糙度，不改变幅值，避免两者混淆。

**方法**（详见 `scripts/run_eval.py` 开头的说明）：ensemble / MC dropout 的 Gaussian 区间（baseline）；
split CP 的几种变体：单模型 σ≡1（最简单的 conformal baseline）、ensemble 均值 σ≡1、ensemble 均值 σ=ensemble std（主方法）、MC dropout；pointwise CP；
weighted CP（权重用闭式 oracle 似然比、截断到前 K 个模式的似然比，或 logistic 回归分类器估计）。

**统计**：3 个训练 seed × 每个 seed 100 次随机 cal/test 划分。报告时先在 seed 内平均，再给出 seed 间的 mean ± std。

**消融**：校准集大小 n_cal、ensemble 成员数、σ 下限（`--ablations`）；weighted CP 的权重来源和模式截断。

**已知的预期失败**（failure analysis 的主线）：
- concept shift 下，所有基于 exchangeability 的方法都会失去覆盖保证，输入端的任何重加权都没用；
- γ shift 下，似然比是对所有 Fourier 模式求和。高频模式下目标方差超过源方差的两倍，权重的方差为无穷大，有效样本量随之崩溃，即使很小的 shift 也会给出无限宽的 band。
  这是无限维下不同 γ 的 Gaussian 测度相互奇异（Feldman–Hájek）在有限分辨率下的表现。
  截断到前 K 个模式能得到有限的 band，但用的是"错误的"权重，覆盖保证不再成立。

## 五、调参

所有设置都在 `src/config.py`。改完后删除 `data/<size>` 重新生成。
如果 full 训练后 ID relative L2 不理想，先调 `TRAIN["full"]["epochs"]` 和 `FNO` 的 width/modes，并在报告中说明两种方法使用了相同的调参预算。
