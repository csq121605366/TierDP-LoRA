# TierDP-LoRA 理论笔记（M1）

**日期：** 2026-12-10
**状态：** 命题与证明初稿；T1–T6 已由 E0/E1 数值核验
**配套代码：** `src/tierdp/accounting.py`、`src/tierdp/allocation.py`、`scripts/e1_toy.py`

---

## 0. 摘要

在同一次 LoRA 微调中，用户自报预算 $\varepsilon_i$，共享一个适配器。本文固定一类机制：按用户 Poisson 采样、整向量裁剪、事前固定权重、共同高斯噪声。在此机制类中证明：

1. **逐用户会计分离**：用户 $i$ 的保证只由 $(q_i,\sigma_i)$ 决定（命题 1）。
2. **成本不变量**：每步隐私支出只由 $\kappa_i=\mu_iC_i/s$ 决定，采样率在一阶上不进入（命题 2）。
3. **影响上限**：$\rho_i\le sK_i/C_i$，组份额硬上限为 $\sum_{i\in g}K_i/C_i$ 的占比（定理 1）。
4. **最优分配**：信噪比最优的份额为 $\rho_i\propto K_i/C_i$，即朴素异质采样（定理 2）。
5. **公平价格**：把份额从最优拉向均匀需要放大噪声 $\Phi(\rho)$ 倍，闭式可算（定理 3）。
6. **完全补偿 ≡ 统一最严预算**：两者给出同一机制，宽松用户的预算增量被全部浪费（推论 1）。
7. **裁剪通道**：等 $C$ 不等于等处理；欠加权组梯度更大、被裁更多，形成正反馈（命题 4）。
8. **采样调度**：固定份额时，采样率只改变方差与算力（命题 5）。

结论把"有限补偿能否救回严格组"变成"沿前沿移动的价格问题"。

---

## 1. 设定

### 1.1 参与者与数据

用户 $i=1,\dots,N$，本地训练集 $D_i$。邻接：把某个 $D_i$ 换成空集（或反向），其余不变。名册与预算元数据 $\{(\varepsilon_i,q_i,C_i,w_i)\}$ 事前公开固定。

### 1.2 机制

第 $t$ 步（$t=1,\dots,T$）：

1. 独立以概率 $q_i$ 抽中用户 $i$，得 $S_t$；
2. 用户内部聚合：$g_{i,t}=\sum_{r\in B_i}\nabla\ell(\theta_t;r)$；
3. 整向量裁剪：$\bar g_{i,t}=g_{i,t}\min(1,C_i/\|g_{i,t}\|)$；
4. 加权求和并加噪：$A_t=\sum_{i\in S_t}w_i\bar g_{i,t}+\xi_t$，$\xi_t\sim\mathcal N(0,s_{\text{raw}}^2I)$；
5. 用**事前固定的公开因子** $S=\sum_j\mu_j$ 归一化并更新：
$$\theta_{t+1}=\theta_t-\eta\,\frac{A_t}{S},\qquad \mu_i=q_iw_i .$$

记号：$s:=s_{\text{raw}}/S$ 为归一化噪声标准差；$\rho_i:=\mu_i/S$ 为影响份额；
$$\kappa_i:=\frac{\mu_iC_i}{s_{\text{raw}}}=\frac{\rho_iC_i}{s}.$$

### 1.3 假设

- **A1（冻结）**：训练步数 $T$、$\delta$、基座与 LoRA 结构、归一化因子 $S$ 都与数据无关。
- **A2（共同噪声）**：所有用户共用同一个 $s_{\text{raw}}$，且 $s_{\text{raw}}$ 不随私有数据变化。
- **A3（会计表）**：存在逐档函数 $K_i=K(\varepsilon_i,q_i,T,\delta)$，使得 $\kappa_i\le K_i$ 等价于用户 $i$ 的 $T$ 步累计保证不超过 $(\varepsilon_i,\delta)$。$K$ 由 `accounting.py` 数值求解，改进 RDP 转换为上界、PLD 为证书。

---

## 2. 命题 1（逐用户会计分离）

**陈述.** 固定其他用户的全部随机性与数据，用户 $i$ 的加入/退出只改变 $A_t$ 中的一项 $w_i\bar g_{i,t}$。因此对任意相邻 $D,D'$，机制对用户 $i$ 的保证是 $T$ 次复合的 Poisson 采样高斯机制 $\mathrm{PSGM}(q_i,\sigma_i)$，其中
$$\sigma_i=\frac{s_{\text{raw}}}{w_iC_i}=\frac{q_i}{\kappa_i}.$$

**证明.** 条件在 $\theta_t$ 与其余用户的抽取结果上，$A_t$ 的两种分布相差一个确定性平移；高斯的平移不变性使这一步等价于敏感度为 $w_iC_i$、噪声为 $s_{\text{raw}}$ 的高斯机制与 Bernoulli$(q_i)$ 的混合，即 PSGM。对 $t$ 做标准 RDP 复合（条件于历史，逐步界可加），再用 $K_i$ 的定义得证。∎

**说明.** 这里的"条件在 $\theta_t$"是 DP-SGD 分析的标准步骤；由于 $\theta_t$ 依赖数据，复合时逐步界需在给定前序随机性的条件下成立，Poisson 采样保证这一点。归一化因子必须公开固定（A1）；若它随私有用户的增删重算，本命题不成立。

**核验.** `tests/test_accounting.py::test_solver_roundtrip`、`test_tier_table_respects_budgets`；E0 表 D 的 slack≈1。

---

## 3. 命题 2（成本不变量）

**陈述.** 记 $r_i(\alpha)$ 为用户 $i$ 的单步 RDP。当 $\kappa_i\to0$ 时
$$r_i(\alpha)=\frac{\alpha}{2}\kappa_i^2+O(\kappa_i^4\,\mathrm{poly}(\alpha)),$$
且 $q_i$ 只通过高阶项进入。

**证明.** 整数阶 PSGM 的闭式
$$r(\alpha)=\frac{1}{\alpha-1}\log\mathbb E_{k\sim\mathrm{Bin}(\alpha,q)}\Big[e^{(k^2-k)/(2\sigma^2)}\Big].$$
展开指数并利用 $\mathbb E[k^2-k]=\alpha(\alpha-1)q^2$，得首项 $\frac{\alpha q^2}{2\sigma^2}=\frac{\alpha}{2}\kappa^2$。二阶项含 $\mathbb E[(k^2-k)^2]=O(\alpha^4q^4)$，故为 $O(\kappa^4)$。∎

**数值边界.** 精确会计显示该近似要求 $\sigma_i=q_i/\kappa_i\gtrsim5$（E0 表 A、B）。$\varepsilon=8$、$q=0.02$ 时 $\sigma\approx0.8$，实际成本高于首项估计，方向保守。

**推论（补偿的价格标签）.** 逆概率补偿 $w_i=1/q_i$ 使 $\kappa_i=C_i/s$，与 $q_i$ 无关。采样放大带来的成本下降恰好被权重放大带来的敏感度上升抵消：**放大红利就是补偿预算**。

**核验.** E0 表 A：固定 $\kappa=10^{-3}$ 扫 $q\in[0.01,1]$，比值 1.000–1.008。

---

## 4. 定理 1（影响上限）

**陈述.** 对任意满足 A1–A3 的可行机制，
$$\rho_i\le\frac{K_i/C_i}{\sum_jK_j/C_j}=:\rho_i^{\text{cap}} .$$
于是组 $g$ 的份额满足
$$\rho_g\le\rho_g^{\text{cap}}:=\frac{\sum_{i\in g}K_i/C_i}{\sum_jK_j/C_j}.$$

**证明.** $\kappa_i=\rho_iC_i/s\le K_i\Rightarrow\rho_i\le sK_i/C_i$。对 $i$ 求和并用 $\sum_i\rho_i=1$ 得 $1\le s\sum_iK_i/C_i$，即 $s\ge1/\sum_iK_i/C_i$。代回得 $\rho_i\le K_i/C_i\cdot\sum_jK_j/C_j$ 的归一化形式。∎

**含义.** 预算差异直接给出影响力差异，任何权重方案都无法突破。这个上限是**机制类内**的结论（见 §11 的边界说明）。

**核验.** `tests/test_allocation.py::test_optimal_allocation_binds_all_constraints`；E0 表 D2。

---

## 5. 定理 2（最优分配）

**陈述.** 归一化信噪比 $\mathrm{SNR}:=1/s$。在定理 1 的约束下
$$\max\ \mathrm{SNR}=\sum_i\frac{K_i}{C_i},$$
取等当且仅当 $\rho_i\propto K_i/C_i$。该分配由朴素异质采样（$w_i=1$，$q_i$ 调到使 $\kappa_i=K_i$）实现。

**证明.** 由 $1=\sum_i\rho_i=\sum_i\frac{\rho_iC_i}{K_i}\cdot\frac{K_i}{C_i}\le\max_i\frac{\rho_iC_i}{K_i}\cdot\sum_i\frac{K_i}{C_i}$ 与 $\mathrm{SNR}=1/\max_i(\rho_iC_i/K_i)$ 立得。等号条件为所有 $\rho_iC_i/K_i$ 相等。∎

**含义.** 对**总体**效用，朴素异质采样已是最优。补偿只能让它离开最优点，换取组间均衡。

**核验.** E1 §2：$\lambda=0$ 的实测组损失与预测一致；`test_any_other_allocation_has_lower_snr`。

---

## 6. 定理 3（公平价格）

**陈述.** 对任意目标份额 $\rho$，
$$\mathrm{SNR}(\rho)=\frac{1}{\max_i(\rho_iC_i/K_i)},\qquad
\Phi(\rho):=\frac{\mathrm{SNR}_{\max}}{\mathrm{SNR}(\rho)}
=\Big(\sum_j\frac{K_j}{C_j}\Big)\max_i\Big(\frac{\rho_iC_i}{K_i}\Big)\ \ge1 .$$
$\Phi(\rho)$ 即让该份额可行的最小噪声相对最优分配的放大倍数。

**推论.** 等规模两组、等裁剪、$\varepsilon_A:\varepsilon_B=1:8$ 时，$\rho^{\text{cap}}=(1/9,8/9)$，$\mathrm{SNR}_{\max}=9$；均匀份额 $\rho=(1/2,1/2)$ 时 $\mathrm{SNR}=2$，$\Phi=4.5$（约 6.5 dB）。四档 $\{1,2,4,8\}$、$T=1000$、$q=0.1$ 的实测 $\Phi=3.05$（9.7 dB，E0 表 D2）。

**核验.** `test_price_increases_toward_equal_share`、`test_equal_share_price_equals_max_ratio`；E1 表的 SNR 与 Φ 列。

---

## 7. 推论 1（完全补偿 ≡ 统一最严预算）

**陈述.** 设所有用户共享 $q$ 与 $C$。完全逆概率补偿（$w_i=1/q$）给出 $\mu_i$ 相等，即 $\rho_i=1/N$。在**同一采样率、同一归一化**下，这也正是"把所有用户按最紧预算 $\varepsilon_{\min}$ 处理"的那一个统一预算机制：两者的抽样律、权重与噪声完全相同，$s=C/(NK_{\min})$。

**证明.** 完全补偿下 $\mu_i=1$，归一化后 $w_i=1/(Nq)$。统一最严预算下所有 $K_i=K_{\min}$，约束取等给 $\mu_i=1/N$、$w_i=\mu_i/q=1/(Nq)$，即同一组 $(q_i,w_i)$；$s=\max_i(\rho_iC/K_i)=C/(NK_{\min})$ 也相同。∎

**说明.** 统一最严预算作为**预算约束**允许多个机制；推论指出的是其中与完全补偿重合的那一个。它足以说明：完全补偿没有让宽松用户用上任何一点多余预算。

**含义.** 宽松用户多出来的预算被**全部浪费**：他们的采样率或权重都被压到最严格用户的水平。这是 README 止损情形的定理版本。

**核验.** E1 的等价性检验：两种配置的噪声 $s$ 完全相同，1000 步轨迹最大差 $2.2\times10^{-16}$（$\varepsilon=(8,64)$）与 $1.1\times10^{-15}$（$\varepsilon=(1,8)$）。

---

## 8. 命题 4（裁剪通道）

**陈述.** 设 $h_i(\theta)=\mathbb E[\min(1,C_i/\|g_i(\theta)\|)]$。总体定点满足
$$\sum_i\rho_i\,h_i(\theta^\*)\,(\theta^\*-\theta_i^\*)=0 .$$
在裁剪轻微时，有效份额为
$$\rho_i^{\text{eff}}=\frac{\rho_i h_i}{\sum_j\rho_j h_j}.$$

**证明.** 对期望更新取零得第一式；在 $\theta^\*$ 附近把 $h_i$ 视为常数，方程线性化后即为 $\rho_i h_i$ 加权的均值，故第二式成立。∎

**正反馈.** $h_i$ 随 $\|\theta-\theta_i^\*\|$ 递减。欠加权的组离模型更远、梯度更大、被裁更多，$\rho^{\text{eff}}$ 进一步下降。E1 §3：固定 $\rho=(0.286,0.714)$，$C$ 从 3 降到 0.25 时 $h_0$ 从 1.000 降到 0.279、$h_1$ 从 1.000 降到 0.433，$\rho_0^{\text{eff}}$ 从 0.286 降到 0.205，组0 损失从 0.954 升到 1.045。

**含义.** "仅异质裁剪"这一臂的收益/损失可由 $h_g$ 预测；同时它给出一条**不需要额外隐私成本**的调节通道：严格组用更小的 $C_i$ 换取更高的允许权重 $K_i/C_i$，代价是裁剪偏差。

---

## 9. 命题 5（采样调度）

**陈述.** 单步估计的每坐标方差为
$$\mathrm{Var}(\Delta_t)=s^2+\sum_i q_i(1-q_i)\,w_i^2\,\frac{\|\bar g_{i,t}\|^2}{d}.$$
固定 $\mu_i$ 时 $w_i=\mu_i/q_i$，第二项化为 $\sum_i\mu_i^2\frac{1-q_i}{q_i}\frac{\|\bar g_{i,t}\|^2}{d}$，随 $q_i$ 增大而下降，而隐私成本不变（命题 2）。

**含义.** 采样率只买两样东西：算力（越小越省）与方差（越大越小）。在算力允许时应当"人人每步都在、用轻权重"。E0 进一步表明 $\kappa_{\max}(q)$ 随 $q$ 弱增，稠密采样在预算一侧也不吃亏。

**核验.** `test_kappa_weakly_increasing_in_q`；E1 未单独扫 $q$，留待 E2。

---

## 10. 命题 6（有限步动力学）

**陈述.** 在二次模型 $\ell_i(\theta)=\frac12\|\theta-\theta_i^\*\|^2$、裁剪不激活时，
$$\mathbb E[\theta_T]=\bar\theta+(1-\eta)^T(\theta_0-\bar\theta),\qquad \bar\theta:=\sum_i\rho_i\theta_i^\*.$$
噪声不改变定点，只增加方差；因此组间差异在**种子平均**上可辨，在单次运行上可能被噪声淹没。

**推论（组损失的闭式）.** 等组内份额时
$$L_g=\tfrac12\big[\rho_{\text{other}}^2\|m_A-m_B\|^2+\sigma_{\text{within}}^2\big].$$

**核验.** E1：$\lambda\in\{0,0.25,0.5,0.75,1\}$ 的种子平均损失与闭式的相对偏差为 1.0%/1.6%/2.1%（$\varepsilon=(8,64)$）与 2.5%/7.2%/11.7%（$\varepsilon=(1,8)$），全部低于 20% 判据。单次运行损失在 $\varepsilon=(1,8)$、$\lambda=1$ 时为 2.64，而种子平均为 0.717，符合"噪声主导"的判断。

---

## 11. 边界：本理论不声称什么

1. **不构成效用下界.** 定理 1–3 刻画的是**固定机制类**（共同噪声、逐用户裁剪、线性聚合）。换机制可以绕开上限：按组独立加噪、组专属适配器、组专属秩、分组聚合后再合并。P1 的低秩扩展正是这一方向。
2. **不覆盖非凸动力学.** 命题 6 的闭式只在二次模型成立；LoRA 的非凸训练只能检验"排序与量级"。
3. **不覆盖隐私偏好本身.** 预算档位若可见，改变档位本身构成另一类邻接，需单独定义（README 的 P1 问题）。
4. **不覆盖服务器/名单视图.** 本笔记只对共同适配器的对外发布给保证。
5. **$K_i$ 依赖 $q_i$.** 定理以 $K_i(q_i)$ 表述；一阶理论中 $q$ 不进入，精确会计中有弱依赖（E0 表 B）。

---

## 12. 定理—实验映射

| 命题 | 陈述要点 | 核验 | 状态 |
|---|---|---|---|
| 命题 1 | 逐用户会计分离 | E0 表 C/D、单测 | ✅ |
| 命题 2 | 成本不变量 | E0 表 A/B | ✅ |
| 定理 1 | 影响上限 | 单测、E0 表 D2 | ✅ |
| 定理 2 | 最优分配 = 朴素采样 | 单测、E1 §2 | ✅ |
| 定理 3 | 公平价格 | 单测、E1 SNR/Φ 列 | ✅ |
| 推论 1 | 完全补偿 ≡ 统一最严 | E1 等价性检验（1e-15） | ✅ |
| 命题 4 | 裁剪正反馈 | E1 §3 | ✅（玩具） |
| 命题 5 | 采样调度 | 单测；E2 待做 | ⏳ |
| 命题 6 | 有限步偏差/方差 | E1 §2 | ✅ |

---

*本笔记由 ClawsGO Science Agent 起草。证明为初稿，正式稿将补充完整的 RDP 复合条件与 PLD 证书口径。*
