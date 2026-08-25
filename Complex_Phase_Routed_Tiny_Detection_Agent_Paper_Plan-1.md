# 基于局部复解析响应与变换属性路由的微小目标检测
## Agent 研究、实现、验证与论文写作任务书

> **文档用途**：本文件不是一份已经成立的论文稿，而是一份可直接交给 Agent 执行的研究任务书。Agent 必须先完成查重、机制验证和端到端实验；只有核心假设与指标均成立后，才能进入正式论文写作。
>
> **暂不使用正式方法名。** 在机制验证完成前，只使用描述性名称：
>
> - 局部复解析分解（Local Complex Analytic Decomposition）
> - 相位门控中心回归（Phase-Gated Center Regression）
> - 中心—尺度因子化检测头（Center–Extent Factorized Head）
> - 幅度稳定分类残差（Modulus-Stable Classification Residual，可选）

---

# 0. 总目标与不可违反的约束

## 0.1 研究目标

围绕 RGB 遥感/航拍微小目标检测，设计一个可插入 YOLO11-P2 检测器的结构模块，目标是：

1. **直接提高原始验证集上的 AP**，而不是依靠修改验证标注、人工重标、后处理重排序或新的评价指标；
2. 重点改善微小目标的精确定位，尤其观察：
   \[
   AP_{75},\quad AP_{\mathrm{very\ tiny}},\quad AP_{\mathrm{tiny}}
   \]
3. 保持 P4/P5 原始路径，优先只修改 P2，必要时扩展到 P3；
4. 模块必须有明确计算对象和可验证的机制，不允许使用“高频更重要”“相位包含结构”等空泛叙述替代推导；
5. 先用 YOLO11n、AI-TODv2 5000 图子集、120 epoch 筛选；通过后再扩展到完整数据集与 YOLO11s/m/x。

## 0.2 禁止事项

Agent 不得：

- 编造实验结果、SOTA 数字、消融结果或引用；
- 在尚未获得 FAPR 全文时，声称其没有做任务特定的幅度—相位路由；
- 声称“幅度严格平移不变”或“相位等于目标位置”；
- 把频域、幅相分解、分类回归解耦、中心尺寸参数化分别包装为首次提出；
- 使用人工挑图、人工重标、人工筛选样本作为核心验证；
- 为了救结果随意叠加注意力、蒸馏、额外损失或数据增强；
- 在核心 Gate 失败后继续包装论文故事。

## 0.3 论文成立的最低条件

完整方法至少应满足：

1. 冻结特征的平移探针中，相位表示对带符号小位移的预测显著优于幅度表示；
2. 相位中心分支相对参数量匹配的普通卷积分支，在标准验证集上产生稳定增益；
3. 变换属性路由优于“幅度与相位直接拼接后送入普通 ltrb 回归头”；
4. 主要增益至少部分体现在 \(AP_{75}\)、中心定位误差或 TIDE localization error，而不只是 \(AP_{50}\)；
5. 三个随机种子下结果稳定；
6. 与 FAPR、DERNet、TSCODE 以及相位定位相关工作不存在实质性重复。

---

# 1. 必须先完成的逐公式查重

## 1.1 最接近工作

### A. Decoupled Amplitude and Phase Recalibration for Tiny Object Detection in Remote Sensing

- IEEE TGRS, 2026
- DOI: `10.1109/TGRS.2026.3689908`
- IEEE Document: `11505946`
- 已知公开信息：该工作在 YOLO11 风格检测器中对中间特征进行幅度—相位解耦调制，并指出相位对 tiny-object 结构保持比幅度更直接。

**Agent 必须获得全文并逐公式回答：**

1. 幅度和相位如何计算？是全局 FFT、局部频率变换还是其他形式？
2. 幅度与相位是重新融合为一个通用特征，还是分别进入分类/回归？
3. 相位是否专门用于中心坐标或带符号位移预测？
4. 是否将 bbox 参数分解为中心与尺度？
5. 是否有低幅度区域的相位可靠性门控？
6. 是否使用复数单位向量 \([\cos\phi,\sin\phi]\) 避免相位跳变？
7. head-level refinement 的具体输入、输出和损失是什么？

若 FAPR 已经同时具备“局部复响应 + 相位中心路由 + 中心尺度因子化”，本项目立即停止。

### B. From Spatial to Spectral: An Efficient, Frequency-Guided Feature Representation Learner for Small Object Detection

- arXiv: `2606.23825`
- 重点检查 FDHead。
- 已知公式中，P2 box branch 使用 Haar 高频子带的**绝对值/能量**构造通道门控，classification 保持原特征。

需要明确本文与其差异：

- DERNet 的幅值门控回答“边界响应是否强”；
- 本项目试图验证：保留复响应相位是否能够为中心偏移提供带符号的位置线索；
- 不能贬低 DERNet，也不能声称幅值对定位无效。

### C. Task-Specific Context Decoupling for Object Detection

- arXiv: `2303.01047`
- TSCODE 已经指出分类与定位偏好不同特征上下文：分类偏好语义，定位偏好高分辨率边界。

本文不能声称首次做任务特定特征路由。需要强调的潜在新增点是：

> 不仅按 cls/reg 两个任务分支，还依据输出变量对局部平移的变换规律，把幅度与相位送入具有相应不变性/等变性的变量。

### D. 复小波与相位位移理论

重点阅读：

- Chaudhury & Unser, *On the Shiftability of Dual-Tree Complex Wavelet Transforms*, arXiv:0908.3383
- Chaudhury & Unser, *Gabor Wavelet Analysis and the Fractional Hilbert Transform*, arXiv:0908.3855
- Kingsbury / Selesnick 等 Dual-Tree Complex Wavelet Transform 相关工作

需要准确区分：

- 复小波幅度的近似 shift invariance；
- 相位随局部位移变化；
- 这些性质成立所需的解析、窄带、缓变包络等条件；
- 不能把传统信号模型中的结论无条件搬到深层 CNN 特征上。

## 1.2 扩展检索关键词

Agent 至少检索以下组合，并输出表格：

- `phase-aware object detection localization`
- `complex wavelet object detection phase`
- `Gabor phase bounding box regression`
- `phase center offset detection head`
- `frequency-aware decoupled detection head`
- `center extent factorized object detection regression`
- `translation equivariant bounding box head`
- `phase congruency small object detection`
- `subpixel localization complex wavelet deep network`
- `amplitude phase routing classification localization`

表格字段：

| 论文 | 年份/会议 | 频率表示 | 是否保留相位 | 相位作用位置 | bbox 参数化 | 是否任务特定路由 | 与本项目重合风险 |
|---|---:|---|---:|---|---|---:|---|

---

# 2. 研究问题：不要先讲“频域有用”，先验证变量的变换规律是否匹配

## 2.1 已有模块的明确限制

许多频率增强检测方法使用：

- Haar/DWT 高频幅值；
- 高频能量或绝对值；
- 幅度和相位的通用重标定；
- 将频率特征直接拼接回原特征。

对于一个局部复响应：

\[
Z_k=A_ke^{i\phi_k},
\]

取绝对值后：

\[
|Z_k|=A_k.
\]

若局部平移主要体现为相位旋转：

\[
Z_k'\approx e^{-i\xi_k^\top\tau}Z_k,
\]

则：

\[
|Z_k'|\approx|Z_k|.
\]

因此仅使用幅值的模块可以反映某个方向/频带的响应强度，但在该局部模型下无法区分相反方向的小位移。这个限制只针对“利用幅值单独恢复位移符号”，不能据此否定幅值对边界置信、纹理强度或尺度建模的价值。

## 2.2 检测输出变量具有不同的平移变换规律

设当前检测参考点为：

\[
a=(a_x,a_y),
\]

GT 水平框为：

\[
(x_L,y_T,x_R,y_B).
\]

四边距离：

\[
l=a_x-x_L,\qquad r=x_R-a_x,
\]

\[
t=a_y-y_T,\qquad b=y_B-a_y.
\]

将其精确重写为中心偏移与半尺度：

\[
h_w=\frac{l+r}{2},\qquad o_x=\frac{r-l}{2},
\]

\[
h_h=\frac{t+b}{2},\qquad o_y=\frac{b-t}{2}.
\]

反变换：

\[
l=h_w-o_x,\qquad r=h_w+o_x,
\]

\[
t=h_h-o_y,\qquad b=h_h+o_y.
\]

当目标在同一参考点坐标系下平移 \(\tau=(\tau_x,\tau_y)\) 时：

\[
h_w'=h_w,\qquad h_h'=h_h,
\]

\[
o_x'=o_x+\tau_x,\qquad o_y'=o_y+\tau_y.
\]

因此：

- 目标类别身份对小范围平移不变；
- 尺度变量 \((h_w,h_h)\) 对纯平移不变；
- 中心偏移 \((o_x,o_y)\) 对平移等变。

本项目的核心不是“频率增强”，而是验证并利用：

\[
\boxed{
\text{局部复响应的幅度/相位变换属性}
\leftrightarrow
\text{检测输出变量的不变/等变属性}
}
\]

---

# 3. 数学依据与必须写明的适用条件

## 3.1 局部窄带模型

对某个方向 \(k\) 的局部特征，可以使用缓变包络的窄带模型近似：

\[
X(u)\approx a_k(u)\cos\bigl(\xi_k^\top u+\varphi_k(u)\bigr),
\]

其中：

- \(\xi_k\) 是局部中心频率向量；
- \(a_k(u)\) 是缓慢变化的包络；
- \(\varphi_k(u)\) 是缓慢变化的局部相位修正。

使用与 \(\xi_k\) 匹配的复解析/近似解析滤波器：

\[
\psi_k=\psi_k^R+i\psi_k^I,
\]

得到：

\[
Z_k(u)=X*\psi_k\approx \kappa_k a_k(u)e^{i(\xi_k^\top u+\varphi_k(u))}.
\]

当输入发生小平移：

\[
T_\tau X(u)=X(u-\tau),
\]

若 \(a_k\) 与 \(\varphi_k\) 在 \(\tau\) 范围内变化较慢，则在同一采样位置附近：

\[
|Z_k[T_\tau X](u)|\approx|Z_k[X](u)|,
\]

\[
\operatorname{wrap}
\left(
\angle Z_k[T_\tau X](u)-\angle Z_k[X](u)
\right)
\approx-\xi_k^\top\tau.
\]

## 3.2 论文中必须保留的限定

必须明确：

1. 上述关系是**局部窄带近似**，不是对任意图像、任意 CNN 特征的普适等式；
2. 深层特征经过卷积、归一化和非线性，是否仍保留可用的相位—位移关系必须实验验证；
3. 相位还受目标外观、方向、背景和通道响应影响，不能单独解释为位移；
4. 低幅度处相位不稳定，因此必须使用幅度可靠性门控；
5. 模块始终保留原始检测特征，相位只作为定位增量，不替代全部语义与边界信息。

---

# 4. 总体架构

主线应分为“验证版本”和“论文主版本”。不得一次性同时改频率表示、参数化、损失和分类头，否则无法判断增益来源。

```mermaid
flowchart LR
    F[P2/P3 feature] --> R[1x1 channel reduction]
    R --> C[Fixed local complex analytic filters]
    C --> A[Modulus A]
    C --> P[Unit phase cosφ/sinφ]
    A --> Q[Amplitude reliability gate]
    Q --> PG[Phase features]

    F --> BaseCls[Original classification path]
    A --> MCR[Optional modulus residual]
    MCR --> BaseCls

    F --> Extent[Extent branch: half width/height]
    A --> Extent

    F --> Cx[Horizontal center branch]
    PG --> Cx
    F --> Cy[Vertical center branch]
    PG --> Cy

    Extent --> Decode[Decode l,t,r,b]
    Cx --> Decode
    Cy --> Decode
    Decode --> Box[Final boxes]
```

核心模块：

1. 局部复解析分解；
2. 幅度门控的相位中心分支；
3. 中心—尺度因子化回归头；
4. 幅度稳定分类残差仅作为可选模块，必须通过独立 Gate 后才进入主论文。

---

# 5. 模块一：局部复解析分解

## 5.1 输入与插入位置

默认仅应用于 P2；通过后再测试 P2+P3。

设：

\[
F_l\in\mathbb R^{B\times C_l\times H_l\times W_l}.
\]

先压缩通道：

\[
X_l=W_l^{red}*F_l,
\qquad
X_l\in\mathbb R^{B\times C_r\times H_l\times W_l},
\]

默认：

- YOLO11n：\(C_r=16\) 或 24；
- YOLO11s/m：\(C_r=24\) 或 32；
- 先固定一个统一值做公平实验。

## 5.2 固定复 Gabor/Morlet 滤波器

方向：

\[
\theta_k\in\left\{0,\frac\pi4,\frac\pi2,\frac{3\pi}4\right\}.
\]

中心频率：

\[
\xi_{k,s}=\omega_s(\cos\theta_k,\sin\theta_k).
\]

实部与虚部：

\[
\psi_{k,s}^{R}(u)
=
\exp\left(-\frac{\|u\|^2}{2\sigma_s^2}\right)
\cos(\xi_{k,s}^\top u),
\]

\[
\psi_{k,s}^{I}(u)
=
\exp\left(-\frac{\|u\|^2}{2\sigma_s^2}\right)
\sin(\xi_{k,s}^\top u).
\]

实现要求：

- 默认 kernel size 5 或 7；
- 每个核减去均值并做 L2 归一化；
- 固定为 buffer，不参与训练；
- 使用 grouped/depthwise convolution；
- 实部和虚部可合并为一次 grouped convolution 的 \(2KS\) 个输出；
- 初始只使用 4 个方向、1 个尺度，避免高分辨率 P2 计算过大。

## 5.3 幅度与单位相位

\[
R_{l,k}=X_l*\psi_k^R,
\qquad
I_{l,k}=X_l*\psi_k^I.
\]

\[
A_{l,k}
=
\sqrt{R_{l,k}^2+I_{l,k}^2+\epsilon}.
\]

禁止直接使用 `atan2` 后将角度作为普通实数输入，因为 \(-\pi\) 与 \(\pi\) 存在不连续跳变。使用单位复向量：

\[
U_{l,k}^{R}=\frac{R_{l,k}}{A_{l,k}+\epsilon},
\qquad
U_{l,k}^{I}=\frac{I_{l,k}}{A_{l,k}+\epsilon}.
\]

即：

\[
U_{l,k}=[\cos\phi_{l,k},\sin\phi_{l,k}].
\]

## 5.4 低幅度相位可靠性门控

低幅度处的相位对噪声极其敏感。定义：

\[
q_{l,k}
=
\frac{\operatorname{sg}(A_{l,k})^2}
{\operatorname{sg}(A_{l,k})^2+\lambda_{l,k}},
\]

其中：

- \(\lambda_{l,k}>0\)，通过 `softplus` 参数化；
- 默认对 \(A\) stop-gradient，避免检测损失通过无意义地放大幅度来打开相位门；
- 将“不 detach 幅度”作为消融。

相位特征：

\[
\widetilde U_{l,k}
=
q_{l,k}[U_{l,k}^{R},U_{l,k}^{I}].
\]

---

# 6. 阶段 A：相位中心残差分支（机制验证版本）

这一步必须先于完整参数化改造，用于验证相位是否在端到端检测中真的提供定位增益。

## 6.1 保持原始 DFL 回归

原 YOLO11-P2 box branch 仍预测：

\[
p_l,p_t,p_r,p_b,
\]

通过 DFL 期望解码得到基础框：

\[
\hat b^0=(\hat c_x^0,\hat c_y^0,\hat w^0,\hat h^0).
\]

## 6.2 相位仅预测中心残差

按方向构造：

\[
P_l^x
=
\operatorname{Concat}_{k}
\left(
\frac{|\xi_{k,x}|}{\|\xi_k\|}
\widetilde U_{l,k}
\right),
\]

\[
P_l^y
=
\operatorname{Concat}_{k}
\left(
\frac{|\xi_{k,y}|}{\|\xi_k\|}
\widetilde U_{l,k}
\right).
\]

使用轻量投影：

\[
G_l^x=\operatorname{DWConv}_{3\times3}
\bigl(\operatorname{PWConv}(P_l^x)\bigr),
\]

\[
G_l^y=\operatorname{DWConv}_{3\times3}
\bigl(\operatorname{PWConv}(P_l^y)\bigr).
\]

与原回归特征残差融合：

\[
F_l^x=F_l^{reg}+\gamma_l^xG_l^x,
\]

\[
F_l^y=F_l^{reg}+\gamma_l^yG_l^y,
\]

其中：

\[
\gamma_l^x=\gamma_l^y=0
\]

初始化，确保初始网络严格退化到 baseline。

预测：

\[
\delta_x=\tanh(h_x(F_l^x)),
\qquad
\delta_y=\tanh(h_y(F_l^y)).
\]

最终中心：

\[
\hat c_x=\hat c_x^0+\eta_l s_l\delta_x,
\]

\[
\hat c_y=\hat c_y^0+\eta_l s_l\delta_y,
\]

其中：

- \(s_l\) 为 stride；
- \(\eta_l\in\{0.5,1.0\}\) 做消融；
- 宽高保持 \(\hat w^0,\hat h^0\) 不变。

## 6.3 损失

- 原 DFL loss 仍监督基础 ltrb 分布；
- IoU loss 使用最终修正框；
- 分类和 assignment 不变；
- 初始版本不要加额外 center loss，避免无法区分增益来自相位还是额外监督。

## 6.4 阶段 A 的结论

只有当：

- 相位中心残差优于参数量匹配的普通卷积残差；
- 优于幅值输入的中心残差；
- 改善中心误差和 \(AP_{75}\)；

才进入阶段 B。

---

# 7. 阶段 B：中心—尺度因子化回归头（论文主版本）

## 7.1 为什么需要参数化对齐

若相位直接 concat 到普通 ltrb head，网络仍需自行学习：

\[
\text{水平位移}
\Rightarrow
l\downarrow,\quad r\uparrow,
\]

\[
\text{垂直位移}
\Rightarrow
t\downarrow,\quad b\uparrow.
\]

中心—尺度参数化显式暴露：

- 平移不变的 extent；
- 平移等变的 center offset。

但必须明确：中心/尺寸参数化本身并不新，本文的潜在创新来自“相位表示与平移等变量的结构化耦合”。

## 7.2 使用归一化中心比例

对于 anchor point 在 GT 内部的正样本，定义：

\[
\rho_x
=
\frac{r-l}{r+l+\epsilon}
=
\frac{c_x-a_x}{h_w}
\in[-1,1],
\]

\[
\rho_y
=
\frac{b-t}{b+t+\epsilon}
=
\frac{c_y-a_y}{h_h}
\in[-1,1].
\]

反变换：

\[
l=h_w(1-\rho_x),
\qquad
r=h_w(1+\rho_x),
\]

\[
t=h_h(1-\rho_y),
\qquad
b=h_h(1+\rho_y).
\]

这样自动保证：

\[
l,r,t,b\ge0.
\]

Agent 必须检查所使用 Ultralytics commit 中，TAL 最终正样本是否严格位于 GT 内。若存在例外：

- 记录比例；
- 对 \(\rho\) 进行截断；
- 或改用 stride-normalized signed center offset；
- 不得悄悄忽略。

## 7.3 尺度分支

尺度分支输入：

\[
F_l^{ext}
=
F_l^{reg}
+
\gamma_l^{A}
W_l^A\bigl(\log(1+A_l)\bigr),
\]

其中 \(\gamma_l^A=0\) 初始化。

预测两个非负离散分布：

\[
p_{h_w},\qquad p_{h_h}.
\]

通过普通 DFL 期望得到：

\[
\hat h_w=\sum_m p_{h_w}(m)m,
\qquad
\hat h_h=\sum_m p_{h_h}(m)m.
\]

注意：不应宣称幅度唯一编码尺度。幅度只是为平移不变变量提供相对稳定的局部强度补充，原始回归特征始终保留。

## 7.4 中心比例分支

水平与垂直分别使用相位特征：

\[
F_l^{\rho_x}
=
F_l^{reg}
+
\gamma_l^xW_l^x(P_l^x),
\]

\[
F_l^{\rho_y}
=
F_l^{reg}
+
\gamma_l^yW_l^y(P_l^y).
\]

预测 signed discrete distributions：

\[
p_{\rho_x},\qquad p_{\rho_y},
\]

bin center 均匀覆盖：

\[
\mathcal B_\rho
=
\left\{-1,-1+\Delta,\ldots,1\right\}.
\]

解码：

\[
\hat\rho_x=\sum_n p_{\rho_x}(n)b_n,
\qquad
\hat\rho_y=\sum_n p_{\rho_y}(n)b_n.
\]

建议：

- 初始 \(R_\rho=17\) 或 21 个 bins；
- 与直接 `tanh` 回归对比；
- 使用 two-hot Signed-DFL 监督，不发明无必要的新损失名。

## 7.5 最终解码

\[
\hat l=\hat h_w(1-\hat\rho_x),
\qquad
\hat r=\hat h_w(1+\hat\rho_x),
\]

\[
\hat t=\hat h_h(1-\hat\rho_y),
\qquad
\hat b=\hat h_h(1+\hat\rho_y).
\]

随后沿用原检测器 `dist2bbox` 等价的坐标转换与 NMS。

## 7.6 损失

\[
L
=
L_{cls}
+
\lambda_{iou}L_{IoU}(\hat b,b^*)
+
\lambda_{dfl}
\left(
L_{ext}+L_{ctr}
\right).
\]

其中：

\[
L_{ext}
=
\frac12
\left[
DFL(p_{h_w},h_w^*)
+
DFL(p_{h_h},h_h^*)
\right],
\]

\[
L_{ctr}
=
\frac12
\left[
SDFL(p_{\rho_x},\rho_x^*)
+
SDFL(p_{\rho_y},\rho_y^*)
\right].
\]

要求：

- 不额外修改 GT；
- 不修改 validation；
- assignment 仍基于解码后的最终框；
- 初始使用与 baseline 相同的 \(\lambda_{iou},\lambda_{dfl}\)；
- 记录各分支梯度范数，若尺度严重失衡再统一调整，而不是为涨点手工反复调权重。

## 7.7 仅修改 P2/P3，保留 P4/P5

主实验优先采用：

- P2：中心—尺度因子化 + 复相位路由；
- P3：先保持 baseline，随后做扩展；
- P4/P5：完全保留原始 ltrb DFL 分支。

不同层的预测最终统一解码成 xyxy 后再进入 TAL/损失/推理。

必须写单元测试验证：

- P4/P5 输出与 baseline 一致；
- P2 的 GT ltrb 经因子化再反解后误差小于 `1e-6`；
- zero-init gate 时模型输出与对应 factorized baseline 一致。

---

# 8. 可选模块：幅度稳定分类残差

这个模块不能预设有效，必须单独验证。

## 8.1 形式

\[
M_l
=
W_l^{cls}
\left(
\operatorname{Concat}_k\log(1+A_{l,k})
\right),
\]

\[
F_l^{cls}
=
F_l+\gamma_l^{cls}M_l,
\qquad
\gamma_l^{cls}=0.
\]

分类 head 使用 \(F_l^{cls}\)，原始分类特征不被替换。

## 8.2 必须避免的错误表述

不能写：

- “分类天然只需要幅度”；
- “幅度严格平移不变”；
- “相位对分类无用”。

可验证的较弱命题是：

> 在固定小范围位移测试中，复响应幅度可能比原特征和实值高频响应更稳定；把它作为残差输入可能降低微小目标分类证据对亚步长位移的波动。

若冻结特征实验或端到端消融不支持，删除该模块，主论文只保留 phase-center 主线。

---

# 9. 工程实现要求

## 9.1 代码结构建议

以当前使用的 Ultralytics fork 为准，记录：

- 仓库 URL；
- commit hash；
- PyTorch/CUDA/Ultralytics 版本；
- 自定义 YOLO11-P2 YAML。

建议新增：

```text
ultralytics/
  nn/modules/
    complex_router.py
    phase_routed_head.py
  utils/
    phase_factorized_loss.py
  cfg/models/11/
    yolo11-p2-phase.yaml
scripts/
  phase_shift_probe.py
  analyze_center_extent_error.py
  profile_phase_head.py
  run_ablation.py
```

## 9.2 GPU 友好实现

- 只对压缩后的 \(C_r\) 通道做复滤波；
- 使用单次 grouped convolution 同时输出所有实部/虚部；
- 默认 4 orientations × 1 scale；
- 不做全局 FFT；
- 不在 P4/P5 上做频率分解；
- 避免 Python 循环逐方向卷积；
- AMP 下对幅度计算使用适当 epsilon，必要时局部转 FP32；
- 记录训练与推理真实 latency，不能只报 FLOPs。

## 9.3 伪代码

```python
class LocalComplexRouter(nn.Module):
    def __init__(self, c_in, c_red=24, orientations=4, kernel_size=5):
        super().__init__()
        self.reduce = Conv(c_in, c_red, 1)
        self.register_buffer("complex_kernels", build_gabor_pairs(...))
        self.log_lambda = nn.Parameter(torch.zeros(orientations))
        self.proj_x = LightweightProjection(...)
        self.proj_y = LightweightProjection(...)
        self.proj_amp = LightweightProjection(...)

    def forward(self, feat):
        x = self.reduce(feat)
        # one grouped conv, then reshape into real/imag
        real, imag = grouped_complex_conv(x, self.complex_kernels)
        amp = torch.sqrt(real.square() + imag.square() + 1e-6)
        unit_r = real / (amp + 1e-6)
        unit_i = imag / (amp + 1e-6)

        amp_ref = amp.detach()
        lam = F.softplus(self.log_lambda)[None, :, None, None]
        reliability = amp_ref.square() / (amp_ref.square() + lam + 1e-6)
        phase = torch.cat([reliability * unit_r, reliability * unit_i], dim=1)

        phase_x = self.proj_x(route_horizontal(phase))
        phase_y = self.proj_y(route_vertical(phase))
        amp_feat = self.proj_amp(torch.log1p(amp))
        return amp_feat, phase_x, phase_y
```

---

# 10. 自动机制验证 Gate

# Gate 0：baseline 定位误差是否主要包含中心偏差？

对 baseline 验证预测进行 GT 匹配，将误差分解为：

\[
e_c
=
\sqrt{
\left(\frac{\hat c_x-c_x^*}{w^*}\right)^2
+
\left(\frac{\hat c_y-c_y^*}{h^*}\right)^2
},
\]

\[
e_s
=
\frac12
\left(
|\log(\hat w/w^*)|
+
|\log(\hat h/h^*)|
\right).
\]

按 object size 分桶，报告：

- center error；
- extent error；
- 与 \(AP_{75}\) 失败的相关性；
- TIDE localization error。

若 tiny object 失败几乎完全来自漏检/分类，而中心偏差不是重要部分，则 phase-center 方向优先级降低。

# Gate 1：相位是否真的编码带符号小位移？

## 数据构造

对训练/验证图像使用 `grid_sample` 做已知平移：

\[
\tau_x,\tau_y
\in
\{-2,-1,-0.5,0.5,1,2\}\text{ pixels}.
\]

要求：

- 同步移动 GT；
- 排除边界裁切目标；
- 只保留平移前后仍落在同一 P2 参考 cell 邻域的目标；
- 所有探针只在训练集拟合，在验证集评估。

## 表示对比

使用完全相同容量的线性 probe 或两层小 MLP，输入：

1. raw P2 feature；
2. real Gabor response；
3. high-frequency magnitude；
4. complex modulus；
5. raw real+imag；
6. unit phase；
7. amplitude-gated unit phase；
8. 参数量匹配的普通卷积特征。

预测：

\[
(\tau_x,\tau_y).
\]

报告：

- MAE；
- \(R^2\)；
- x/y 位移符号准确率；
- 按 object size、类别、背景复杂度分桶；
- P2 与 P3 对比。

核心要求：

\[
\text{phase sign accuracy}
>
\text{magnitude sign accuracy}
\]

且 amplitude-gated phase 应优于未门控 phase。

## 理论关系诊断

计算 circular phase difference：

\[
\Delta\phi_k
=
\operatorname{atan2}
\left(
\sin(\phi_k'-\phi_k),
\cos(\phi_k'-\phi_k)
\right).
\]

比较：

\[
\Delta\phi_k
\quad\text{与}\quad
-\xi_k^\top\tau.
\]

报告 circular correlation 和线性拟合误差。

若相位并不比幅值更能辨别位移正负，项目停止。

# Gate 2：阶段 A 相位中心残差是否优于容量控制？

同一 baseline 下比较：

1. 不加残差；
2. 普通卷积中心残差；
3. real Gabor 中心残差；
4. magnitude 中心残差；
5. real+imag 中心残差；
6. unit phase 中心残差；
7. amplitude-gated phase 中心残差。

要求相位版本：

- 标准 val AP 有增益；
- 中心误差下降；
- \(AP_{75}\) 或 localization error 改善；
- 不是仅增加参数导致。

# Gate 3：结构化路由是否优于通用拼接？

比较：

1. 标准 ltrb head + amplitude/phase concat；
2. center–extent factorized head，无频率特征；
3. factorized head + amplitude 同时送所有分支；
4. factorized head + phase 同时送所有分支；
5. factorized head + amplitude/phase 通用融合；
6. transformation-aligned routing：phase→center，raw/amplitude→extent；
7. 完整版本 + 可选 modulus cls residual。

只有第 6 明显优于第 5，才能说明“按变换规律路由”具有额外价值，而不是简单增加频率特征。

---

# 11. 实验路线

## 11.1 快速筛选阶段

- 数据：AI-TODv2 5000 图固定子集；
- 模型：YOLO11n-P2；
- epoch：120；
- 输入尺寸、增强、优化器、学习率、batch 与 baseline 完全一致；
- 至少 3 seeds；
- 每次实验保存完整配置、commit、日志和 checkpoint。

顺序：

1. 复现 baseline；
2. Gate 0/1；
3. 阶段 A；
4. factorized baseline；
5. 阶段 B；
6. 可选 classification residual。

## 11.2 扩展阶段

通过快速筛选后：

1. AI-TODv2 全量；
2. YOLO11s、YOLO11m；
3. 最终 YOLO11x 对照；
4. 第二数据集至少选择一个：TinyPerson、VisDrone2019、DOTA/DIOR 中与任务设定匹配者；
5. 若目标投稿 TGRS，优先加入第二个遥感数据集；
6. 若声称 detector-agnostic，必须在 FCOS/RTMDet/RT-DETR 中至少验证一个，不得只凭口头宣称。

---

# 12. 必须完成的消融

## 12.1 结构消融

| 编号 | 复分解 | phase center | center–extent | amplitude extent | modulus cls | 目的 |
|---|---:|---:|---:|---:|---:|---|
| A0 |  |  |  |  |  | YOLO11-P2 baseline |
| A1 |  |  | ✓ |  |  | 仅参数化变化 |
| A2 | ✓ |  |  | ✓ |  | 幅度增强普通回归 |
| A3 | ✓ | ✓ |  |  |  | 阶段 A |
| A4 | ✓ |  | ✓ | ✓ |  | factorized + amplitude |
| A5 | ✓ | ✓ | ✓ |  |  | phase-center 主干 |
| A6 | ✓ | ✓ | ✓ | ✓ |  | 核心完整版本 |
| A7 | ✓ | ✓ | ✓ | ✓ | ✓ | 可选完整版本 |

## 12.2 表示消融

- modulus only；
- phase only；
- real+imag；
- atan2 phase；
- cos/sin unit phase；
- no amplitude gate；
- detached amplitude gate；
- non-detached amplitude gate；
- fixed Gabor；
- learnable Gabor；
- 参数量匹配的普通 depthwise conv；
- random fixed quadrature filters。

## 12.3 频率配置

- orientations：2 / 4 / 8；
- scales：1 / 2；
- kernel：3 / 5 / 7；
- P2 only / P2+P3；
- \(C_r\)：16 / 24 / 32。

## 12.4 回归参数化

- standard ltrb DFL；
- center residual refinement；
- center–extent direct regression；
- center–extent distribution regression；
- \(\rho\) direct tanh；
- \(\rho\) Signed-DFL。

## 12.5 关键对照

必须包含：

- magnitude-only regression gate，复现/近似 DERNet FDHead 的核心作用点；
- generic amplitude+phase concat；
- factorized head without phase；
- same-FLOPs extra conv；
- same-parameter attention module。

---

# 13. 指标与机制分析

## 13.1 主指标

\[
AP,\quad AP_{50},\quad AP_{75}
\]

以及数据集支持时：

\[
AP_{very\ tiny},\quad AP_{tiny},\quad AP_s.
\]

## 13.2 定位分析

- normalized center error；
- log-scale error；
- IoU distribution；
- TIDE error decomposition；
- 不同尺寸下 \(AP_{75}\)；
- x/y 中心残差的 bias 与 variance；
- phase branch 在低/高幅度区域的效果。

## 13.3 平移稳定性/等变性

对小位移 \(\tau\)：

分类稳定性：

\[
D_{cls}
=
\|s(T_\tau x)-s(x)\|,
\]

中心等变误差：

\[
E_{eq}
=
\left\|
\hat c(T_\tau x)-\hat c(x)-\tau
\right\|.
\]

比较 baseline、magnitude-only、generic fusion、proposed routing。

注意：这些机制指标是辅助证据，不能替代标准 AP。

## 13.4 复杂度

必须报告：

- Params；
- GFLOPs；
- peak training memory；
- training iteration time；
- FP16/FP32 inference latency；
- batch=1 与实际 batch；
- P2 complex filter 占总耗时比例。

目标：完整方法相对 YOLO11-P2 baseline 的实际 latency 增幅尽量控制在 10% 以内。若超过，需要精简 \(C_r\)、orientation 或只保留 P2。

---

# 14. 自动化可视化与图表

不得手工挑选“看起来最好”的案例。案例选择规则必须自动化，例如：

- 按 center error 改善最大排序取前 N；
- 按 center error 恶化最大取前 N；
- 按目标尺寸分桶后随机固定 seed 抽样；
- 同时展示成功和失败案例。

建议论文图：

1. **动机图**：同一 tiny object 做 \(\pm1\) pixel 平移；展示 modulus 变化较小、phase vector 旋转，以及 l/r 或 t/b 的反向变化；
2. **整体架构图**：complex decomposition → amplitude/phase routing → center/extent decode；
3. **机制图**：\(\Delta\phi_k\) 与 \(-\xi_k^T\tau\) 的关系；
4. **误差图**：center error 与 extent error 按尺度分桶；
5. **消融图**：generic concat vs transformation-aligned routing；
6. **效率图**：AP–latency 或 AP–GFLOPs；
7. **失败案例**：低幅度、遮挡、密集邻近目标、强周期纹理。

---

# 15. 明确的停止与转向条件

## 15.1 立即停止

满足任一条件即停止当前主线：

1. FAPR 已经实现实质相同的 phase→center、amplitude→extent/cls 路由；
2. Gate 1 中 phase 对带符号位移预测不优于 magnitude 或 raw feature；
3. amplitude gate 不改善 phase reliability；
4. 阶段 A 不优于同容量普通卷积中心残差；
5. generic amplitude+phase concat 与结构化路由效果相同；
6. 增益只来自 factorized head，而 phase 没有额外贡献；
7. 仅 \(AP_{50}\) 涨、\(AP_{75}\) 和 center error 均无改善，却仍声称精确定位；
8. 三 seed 增益不稳定或小于实验噪声。

## 15.2 可转向但必须重新定义论文

- factorized head 显著有效、phase 无效：转向“tiny-object center–extent parameterization”，重新查重，不再保留相位故事；
- phase residual 有效、factorized head无额外收益：保留轻量 phase center refinement，重新评估 novelty；
- modulus cls 有效、phase 无效：与 FAPR/频域分类增强高度拥挤，通常不建议单独成文；
- phase probe 有效但端到端无增益：分析现有回归 head 是否已隐式利用相位，不继续堆模块。

---

# 16. 论文写作框架（仅 Gate 通过后执行）

## 16.1 候选标题

仅供结果成立后选择：

1. **Transformation-Aligned Complex Feature Routing for Tiny Object Detection**
2. **Phase for Position: Transformation-Aligned Center–Extent Regression for Tiny Objects**
3. **Routing Local Complex Responses by Detection-Variable Geometry for Tiny Object Detection**

不要在实验完成前确定标题和 acronym。

## 16.2 Abstract 结构

1. 问题：tiny object 对亚步长位置偏差高度敏感；
2. 现有频率 head 常使用高频幅值或通用幅相重标定；
3. 观察：局部复响应中，幅度与相位对小平移具有不同的近似变换规律，而分类/尺度与中心变量也具有不同的不变/等变规律；
4. 方法：局部复解析分解、幅度可靠性门控、相位中心路由、中心—尺度因子化；
5. 实验：只填真实结果 `[TBD]`；
6. 不夸大理论：写“under a local narrow-band approximation”以及“empirically verified”。

## 16.3 Introduction 逻辑

### 第一段：真实问题

- tiny object 像素少；
- 同样 1 pixel 中心误差导致更严重 IoU 下降；
- 高分辨率 P2 有助于召回，但精确定位仍困难。

### 第二段：现有进展

- task-decoupled heads：分类与定位使用不同上下文；
- frequency-aware modules：保留高频边界与细节；
- amplitude–phase recalibration：频谱偏差与相位结构。

### 第三段：具体缺口

不要写“现有方法忽略相位”，因为 FAPR 已使用相位。准确表达应基于查重结果，例如：

> Existing frequency-aware heads generally treat spectral components as generic enhancement or recalibration cues. They do not explicitly align the transformation behavior of local complex responses with that of individual detection variables.

只有在逐公式确认后才可使用。

### 第四段：核心思路

- local complex modulus is relatively stable to small phase shifts under a narrow-band model；
- phase rotates with signed displacement；
- center offset is translation-equivariant，extent and identity are translation-invariant；
- route phase to center and amplitude/raw features to extent/semantic residuals。

### 第五段：贡献

贡献必须根据最终消融决定。候选：

1. 发现并量化 learned detection feature 中 phase–displacement relation；
2. 提出 phase-gated center regression with low-amplitude reliability；
3. 提出 transformation-aligned center–extent factorized head；
4. 多数据集、跨模型与效率实验。

## 16.4 Method 章节

1. Preliminary：local complex response and translation approximation；
2. Detection-variable transformation analysis；
3. Local complex analytic decomposition；
4. Reliability-gated phase center routing；
5. Center–extent factorized decoding；
6. Optional modulus classification residual；
7. Objective and complexity。

## 16.5 Experiment 章节

1. Datasets and metrics；
2. Implementation details；
3. Main comparison；
4. Ablation；
5. Mechanism verification；
6. Complexity；
7. Generalization；
8. Failure cases。

---

# 17. 写作中的严谨措辞

## 17.1 可以写

- “Under a local narrow-band approximation, small translations mainly induce phase rotations while leaving the local modulus relatively stable.”
- “We empirically examine whether this relation remains exploitable in learned high-resolution detection features.”
- “Phase is used as an auxiliary signed localization cue rather than a complete representation of object position.”
- “The center–extent factorization is an exact coordinate reparameterization.”
- “The method is designed to align representation transformations with output-variable transformations.”

## 17.2 不可以写

- “Phase uniquely determines object location.”
- “Amplitude contains no localization information.”
- “Modulus is perfectly translation invariant.”
- “Existing methods ignore phase.”
- “The proposed method is theoretically guaranteed to improve AP.”
- “This is the first frequency-aware tiny object detector.”
- “Center-size factorization is novel.”

---

# 18. Agent 最终交付物

按顺序交付：

1. `related_work_novelty_audit.md`
   - FAPR 全文逐公式对照；
   - 至少 30 篇高相关论文；
   - 明确 STOP/GO 判断。

2. `baseline_reproduction.md`
   - 数据划分、配置、commit、三 seed；
   - baseline 结果与训练曲线。

3. `phase_shift_probe_report.md`
   - Gate 0/1；
   - 所有自动统计、图表和代码路径；
   - 明确是否继续。

4. `phase_center_residual_report.md`
   - 阶段 A 对照；
   - center error、AP75、复杂度。

5. `factorized_head_report.md`
   - 阶段 B；
   - 参数化与路由消融。

6. `full_experiment_report.md`
   - 全数据、多模型、多 seed、效率。

7. `paper_draft.md` 或 LaTeX 工程
   - 仅在 Gate 全部通过后生成；
   - 所有结果来自实际日志；
   - 所有引用真实可核验。

8. `reproducibility_package/`
   - configs；
   - code diff；
   - environment；
   - commands；
   - checkpoints 索引；
   - raw metrics CSV；
   - plotting scripts。

---

# 19. 核心参考资料

1. Zhuang et al., **Task-Specific Context Decoupling for Object Detection**, arXiv:2303.01047.  
   https://arxiv.org/abs/2303.01047

2. Zheng et al., **Decoupled Amplitude and Phase Recalibration for Tiny Object Detection in Remote Sensing**, IEEE TGRS, 2026, DOI: 10.1109/TGRS.2026.3689908.  
   https://ieeexplore.ieee.org/document/11505946/

3. **From Spatial to Spectral: An Efficient, Frequency-Guided Feature Representation Learner for Small Object Detection**, arXiv:2606.23825.  
   https://arxiv.org/abs/2606.23825

4. Chaudhury and Unser, **On the Shiftability of Dual-Tree Complex Wavelet Transforms**, arXiv:0908.3383.  
   https://arxiv.org/abs/0908.3383

5. Chaudhury and Unser, **Gabor Wavelet Analysis and the Fractional Hilbert Transform**, arXiv:0908.3855.  
   https://arxiv.org/abs/0908.3855

6. Wang et al., **Tiny Object Detection in Aerial Images / AI-TOD**.  
   https://github.com/jwwangchn/AI-TOD

7. Xu et al., **Detecting Tiny Objects in Aerial Images: A Normalized Wasserstein Distance and a New Benchmark / AI-TOD-v2**.  
   https://chasel-tsui.github.io/AI-TOD-v2/

8. Ultralytics YOLO Detect head source.  
   https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/head.py

---

# 20. 最终执行原则

本项目不以“频域模块”作为论文故事起点，而以一个可证伪的问题开始：

\[
\boxed{
\text{在 learned high-resolution detection features 中，
局部复相位是否比幅度提供更可靠的带符号亚步长位移信息？}
}
\]

若答案是否定的，项目停止。

若答案是肯定的，再验证：

\[
\boxed{
\text{把 phase 路由到 center、把 raw/amplitude 路由到 extent，
是否优于通用幅相融合？}
}
\]

只有这两步都成立，才允许将其写成“按检测变量几何变换规律进行复特征路由”的论文。
