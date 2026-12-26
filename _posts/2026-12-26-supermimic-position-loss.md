---
layout: post
title: "Thoughts on SuperMimic (1): Is Position Supervision Redundant?"
title_zh: "对supermimic的思考（1）：位置监督是否冗余？"
date: 2026-12-26 10:40:00+0800
description: "Unpacking the gradient role of position supervision in the SuperMimic world model at three levels: one-step prediction, the pullback metric of multi-step autoregressive rollout, and contact residuals from MuJoCo substeps."
description_zh: "从单步预测、多步自回归 pullback metric 与 MuJoCo 子步接触残差三个层面，拆解 SuperMimic 世界模型中位置监督的梯度作用。"
tags: [world-models, robotics, supermimic]
categories: []
related_posts: true
---

<div class="lang-en" markdown="1">

When reading the training objective of the SuperMimic world model, a natural question comes up: the network predicts velocity increments, and joint positions are obtained purely by integrating velocity. If so, is supervising both velocity and position in the loss just adding the same velocity gradient path twice with different weights?

By the chain rule, the gradient of the loss with respect to the network parameters $$\theta$$ can be written as:

$$
\nabla_\theta \mathcal{L} = J_{f_\theta}^\top \nabla_{\mathbf{y}} \mathcal{L}
$$

With inputs and parameters fixed, the network Jacobian $$J_{f_\theta}$$ is already determined; changing the loss only changes the weighting fed into $$J_{f_\theta}^\top$$. Looking at the SuperMimic paper together with the official code, one-step prediction, multi-step autoregression, and real physical contact each give a different answer.

## One-step prediction: position supervision really is just a higher velocity weight

In `GenCoordRepresentation.apply_prediction` of the official code, the network outputs a velocity increment $$\Delta \hat{v}_t$$, and the next joint state is updated as:

$$
\hat{v}_{t+1} = v_t + \Delta \hat{v}_t, \qquad \hat{q}_{t+1} = q_t + h(v_t + c\,\Delta \hat{v}_t)
$$

where $$h$$ is the control period and $$c$$ is a correction coefficient introduced to match the simulator's multi-substep integration.

First assume the ground-truth trajectory follows this integration rule exactly and the initial state has no error. Denote the velocity prediction error by $$e_v = \Delta \hat{v}_t - \Delta v_t$$; the position error is then $$e_q = h c\, e_v$$. Adding the two terms:

$$
\mathcal{L} = w_v \|e_v\|^2 + w_q \|e_q\|^2 = (w_v + w_q h^2 c^2)\|e_v\|^2
$$

Under this assumption, position supervision can be folded entirely into the velocity weight, and the two give identical gradients for every network parameter.

Plugging in the actual configuration from the official `wm_learner.py` gives a sense of scale. The code sets weights with Bryson's Rule: the nominal joint-position error is 0.1 rad, giving $$w_q = 100$$; the nominal joint-velocity error is 3.14 rad/s, giving $$w_v = 0.1014$$. The paper uses a 50 Hz control rate ($$h = 0.02$$) with 4 MuJoCo substeps per control period, so the correction coefficient is $$c = \frac{4+1}{2 \times 4} = 0.625$$. This yields:

$$
\frac{\mathcal{L}_q}{\mathcal{L}_v} = \frac{100 \times (0.02 \times 0.625)^2}{0.1014} \approx 15.4\%
$$

In other words, under idealized one-step prediction, adding joint-position supervision is equivalent to raising the velocity weight by about 15.4%.

## Multi-step autoregression: position supervision changes the error metric

SuperMimic, however, actually uses $$k=8$$-step autoregressive rollout supervision: only the first state comes from the real simulator, and every later step builds on the model's own predictions. Position errors now accumulate over steps.

To keep the expansion simple, first take $$c=1$$ (plain semi-implicit Euler integration). Let the velocity errors over three consecutive steps be $$e_1, e_2, e_3$$; the three position errors are then $$h e_1$$, $$h(e_1+e_2)$$ and $$h(e_1+e_2+e_3)$$. Expanding the position loss:

$$
\frac{\mathcal{L}_q}{h^2} = e_1^2 + (e_1+e_2)^2 + (e_1+e_2+e_3)^2 = 3e_1^2 + 2e_2^2 + e_3^2 + 4e_1 e_2 + 2e_1 e_3 + 2e_2 e_3
$$

The trailing terms $$4e_1 e_2 + 2e_1 e_3 + 2e_2 e_3$$ are cross terms across time steps. A four-step example shows what they do:

| Metric                                              | Model A (consistent drift) | Model B (alternating cancellation) |
| :-------------------------------------------------- | :------------------------: | :--------------------------------: |
| Velocity errors over steps 1–4                      |      `+1, +1, +1, +1`      |          `+1, -1, +1, -1`          |
| Sum of squared velocity errors                      |             4              |                 4                  |
| Sum of squared position errors (divided by $$h^2$$) |             30             |                 2                  |

With velocity supervision alone, the two models have exactly the same loss, yet Model A keeps drifting away while Model B's errors cancel back and forth. Position supervision separates them by a factor of fifteen.

Going back to the integration coefficient $$c$$ that SuperMimic actually uses, the relationship can be written in matrix form. Stack the three velocity errors and position errors into vectors $$e = [e_1, e_2, e_3]^\top$$ and $$e_q = [e_{q,1}, e_{q,2}, e_{q,3}]^\top$$. Assuming the ground-truth trajectory obeys the same integration rule:

$$
e_q = \underbrace{h \begin{bmatrix} c & 0 & 0 \\ 1 & c & 0 \\ 1 & 1 & c \end{bmatrix}}_{A} e
$$

The lower-triangular matrix $$A$$ is the multi-step integration operator (with $$c=1$$ it reduces to the semi-implicit Euler form expanded above, and the same holds for $$k=8$$ steps). Substituting into the joint loss gives:

$$
\mathcal{L} = w_v e^\top e + w_q e^\top A^\top A e = e^\top (w_v I + w_q A^\top A) e
$$

This is still an extension of the "reweighting the gradient path" intuition, except that the weight matrix is no longer diagonal: it becomes a positive-definite matrix with off-diagonal entries, $$M = w_v I + w_q A^\top A$$. Mathematically, $$A^\top A$$ can be read as the pullback metric induced by the integration map: define a Euclidean distance in the derived position space, then pull it back to the velocity-error space.

The frequency domain makes this clearer. In continuous time, the integrator's frequency response is $$H(j\omega) = \frac{1}{j\omega}$$. Ignoring finite-window boundary effects, the frequency weighting that position supervision adds to velocity errors is roughly:

$$
w(\omega) = w_v + \frac{w_q}{\omega^2}
$$

The lower the frequency, the heavier the penalty. What position supervision mainly suppresses is low-frequency, persistent velocity drift.

## Contact and collisions: position supervision can conflict with velocity supervision

All of the derivations above hide one assumption: positions produced by the real physics engine can be recovered accurately with the world model's integration rule. In MuJoCo, however, one control period contains 4 physics substeps (step size $$\delta t$$), and the correction coefficient $$c$$ is derived assuming constant acceleration within the period.

Once a collision happens, or contact is made or broken, constant acceleration no longer holds. Suppose an object with initial velocity 1 is stopped by a collision within a 4-substep control period, ending at velocity 0:

- Case A (stopped in the 1st substep): the four substep velocities are `0, 0, 0, 0`, and the actual displacement is $$0$$;
- Case B (stopped only in the 4th substep): the four substep velocities are `1, 1, 1, 0`, and the actual displacement is $$3\delta t$$.

Both cases have exactly the same start and end velocities, yet their true displacements differ by $$3\delta t$$, while the fixed integration rule can only produce a single displacement. Denote this irreducible residual from the discretization approximation by $$r$$; the actual optimization objective becomes:

$$
\mathcal{L} = w_v \|e\|^2 + w_q \|Ae - r\|^2
$$

Differentiating with respect to the velocity error $$e$$:

$$
\nabla_e \mathcal{L} = 2(w_v I + w_q A^\top A)e - 2w_q A^\top r
$$

Even when the model predicts velocity perfectly ($$e = 0$$), the gradient is still nonzero. Position supervision then pulls the velocity prediction in the wrong direction, forcing the model to trade velocity accuracy for compensating the integrator's own error.

For contact-rich tasks such as dexterous grasping, in-hand rotation and finger gaiting, this can be checked against data before any retraining. Take real $$(q_t, v_t, q_{t+1}, v_{t+1})$$ directly from the replay buffer and compute the per-step integration residual:

$$
r_t = q_{t+1} - q_t - h\big[v_t + c(v_{t+1} - v_t)\big]
$$

Collect the distribution of $$r_t$$ separately for contact-free motion, stable grasping, contact onset, contact release, and in-hand sliding or finger gaiting, then compare its RMS with the current world model's position-prediction RMSE. If the two are already of the same order, the integration prior itself has become the error floor. One option then is to let the network additionally predict a displacement residual $$\Delta \hat{q}_{\text{res}}$$ to recover the motion information lost inside the substeps, although the extra degrees of freedom may also weaken kinematic consistency in long-horizon rollouts; the trade-off still has to be settled by experiments.

## Back to the general question

For any derived quantity $$z = g(y)$$ computed deterministically from the network output, deciding whether to add extra supervision on it comes down to three questions:

1. Does it bring new information that is not already in the original labels?
2. What error metric (pullback metric) does it pull back onto the original output space?
3. Is the map $$g$$ it relies on accurate on real data, and will it produce gradient conflicts with the main supervision term?

Since the world model ultimately serves to provide gradients to the policy, setting weights from hand-picked position and velocity tolerances may not be optimal. Following this line of thought, one can ask further: what error metric makes the policy gradient given by the world model closest to the policy gradient under the true dynamics?

</div>

<div class="lang-zh" lang="zh-CN" markdown="1">

读 SuperMimic 世界模型的训练公式时，很容易产生一个疑问：网络预测的是速度增量，关节位置完全由速度积分得到。既然如此，在 loss 里同时监督速度和位置，是否只是把速度这条梯度反传路径重复加了两次权？

按链式法则，损失函数对网络参数 $$\theta$$ 的梯度可以写成：

$$
\nabla_\theta \mathcal{L} = J_{f_\theta}^\top \nabla_{\mathbf{y}} \mathcal{L}
$$

输入和参数固定时，网络本身的 Jacobian $$J_{f_\theta}$$ 就已经确定，更换不同的 loss 实际改变的是送入 $$J_{f_\theta}^\top$$ 的权重组合。结合 SuperMimic 的论文与官方代码来看，单步预测、多步自回归与真实物理接触三种情形给出的答案各不相同。

## 单步预测：位置监督确实等价于调高速度权重

在官方代码的 `GenCoordRepresentation.apply_prediction` 中，网络输出速度增量 $$\Delta \hat{v}_t$$，下一时刻的关节状态按下面的公式更新：

$$
\hat{v}_{t+1} = v_t + \Delta \hat{v}_t, \qquad \hat{q}_{t+1} = q_t + h(v_t + c\,\Delta \hat{v}_t)
$$

其中 $$h$$ 是控制周期，$$c$$ 是为了贴合模拟器多子步积分引入的修正系数。

先假设真实轨迹严格服从这个积分公式，且初始状态没有误差。记速度预测误差为 $$e_v = \Delta \hat{v}_t - \Delta v_t$$，那么位置误差就是 $$e_q = h c\, e_v$$。把两项加在一起：

$$
\mathcal{L} = w_v \|e_v\|^2 + w_q \|e_q\|^2 = (w_v + w_q h^2 c^2)\|e_v\|^2
$$

在这个假设下，位置监督可以完全并进速度项的权重里，两者对任意网络参数的梯度完全相同。

代入官方 `wm_learner.py` 的实际配置来看一下量级。代码用 Bryson's Rule 设权重：关节位置的 nominal error 是 0.1 rad，对应权重 $$w_q = 100$$；关节速度的 nominal error 是 3.14 rad/s，对应权重 $$w_v = 0.1014$$。论文里控制频率为 50 Hz（$$h = 0.02$$），每个控制周期包含 4 个 MuJoCo 子步，所以修正系数 $$c = \frac{4+1}{2 \times 4} = 0.625$$。算下来：

$$
\frac{\mathcal{L}_q}{\mathcal{L}_v} = \frac{100 \times (0.02 \times 0.625)^2}{0.1014} \approx 15.4\%
$$

也就是说，在理想的单步预测下，加上关节位置监督，效果等同于把速度监督的权重调高大约 15.4%。

## 多步自回归：位置监督改变了误差度量

但 SuperMimic 实际用的是 $$k=8$$ 步的多步自回归监督（autoregressive rollout），只有第一步状态来自真实模拟器，后面每一步都建立在模型自己的预测之上。这时位置误差会随着步数累积。

为了方便展开，先取 $$c=1$$（最简单的半隐式欧拉积分）。设连续三步的速度误差为 $$e_1, e_2, e_3$$，三步位置误差就分别是 $$h e_1$$、$$h(e_1+e_2)$$ 和 $$h(e_1+e_2+e_3)$$。把位置 loss 展开：

$$
\frac{\mathcal{L}_q}{h^2} = e_1^2 + (e_1+e_2)^2 + (e_1+e_2+e_3)^2 = 3e_1^2 + 2e_2^2 + e_3^2 + 4e_1 e_2 + 2e_1 e_3 + 2e_2 e_3
$$

末尾多出了 $$4e_1 e_2 + 2e_1 e_3 + 2e_2 e_3$$ 这几个跨时间步的交叉项。看一个四步的例子就能明白这些交叉项在做什么：

| 指标                           | Model A（同向漂移） | Model B（正负抵消） |
| :----------------------------- | :-----------------: | :-----------------: |
| Step 1 到 4 的速度误差         |  `+1, +1, +1, +1`   |  `+1, -1, +1, -1`   |
| 速度误差平方和                 |          4          |          4          |
| 位置误差平方和（除以 $$h^2$$） |         30          |          2          |

如果只监督速度，两个模型的 loss 一模一样，但 Model A 会一路漂走，Model B 的误差会来回抵消。位置监督把这两者拉开了十五倍的差距。

回到 SuperMimic 实际采用的积分系数 $$c$$，可以把上述关系写成矩阵形式。将三步的速度误差和位置误差分别排成向量 $$e = [e_1, e_2, e_3]^\top$$ 和 $$e_q = [e_{q,1}, e_{q,2}, e_{q,3}]^\top$$，在真实轨迹满足相同积分规律的前提下，有：

$$
e_q = \underbrace{h \begin{bmatrix} c & 0 & 0 \\ 1 & c & 0 \\ 1 & 1 & c \end{bmatrix}}_{A} e
$$

其中下三角矩阵 $$A$$ 就是多步积分算子（取 $$c=1$$ 时便退化为前面展开的半隐式欧拉形式，推广到 $$k=8$$ 步同理）。代入联合损失，可得：

$$
\mathcal{L} = w_v e^\top e + w_q e^\top A^\top A e = e^\top (w_v I + w_q A^\top A) e
$$

这其实还是“给梯度路径加权”那个直觉的延伸，只不过权重矩阵从对角阵变成了一个带非对角元素的正定矩阵 $$M = w_v I + w_q A^\top A$$。数学上可以把 $$A^\top A$$ 理解成由积分映射诱导出来的 pullback metric（拉回度量）：在派生出来的位置空间里定义欧氏距离，再把它拉回到速度误差空间里。

换到频域看会更清楚。连续时间下积分器的频率响应是 $$H(j\omega) = \frac{1}{j\omega}$$，忽略有限窗口的边界效应，位置监督给速度误差附加的频率权重大致是：

$$
w(\omega) = w_v + \frac{w_q}{\omega^2}
$$

频率越低，惩罚越重。位置监督重点压制的就是低频、持续性的速度漂移。

## 接触与碰撞：位置监督可能与速度监督冲突

前面的推导都藏着一个前提：真实物理引擎跑出来的位置，也能用世界模型这套积分公式准确算回去。但在 MuJoCo 里，一个控制周期包含 4 个物理子步（步长 $$\delta t$$），修正系数 $$c$$ 是在“周期内加速度恒定”的假设下推出来的。

一旦发生碰撞、接触建立或解除，加速度恒定就不成立了。假设一个物体初速度为 1，在一个 4 子步的控制周期内撞停，末速度变成 0：

- 情况 A（第 1 个子步就撞停）：四个子步速度依次是 `0, 0, 0, 0`，实际位移是 $$0$$；
- 情况 B（第 4 个子步才撞停）：四个子步速度依次是 `1, 1, 1, 0`，实际位移是 $$3\delta t$$。

两种情况的起点速度和终点速度完全相同，真实位移却差了 $$3\delta t$$，而固定的积分公式只能算出同一个位移。把这种离散化近似带来的不可消除残差记为 $$r$$，真实的优化目标就变成了：

$$
\mathcal{L} = w_v \|e\|^2 + w_q \|Ae - r\|^2
$$

对速度误差 $$e$$ 求导：

$$
\nabla_e \mathcal{L} = 2(w_v I + w_q A^\top A)e - 2w_q A^\top r
$$

哪怕模型已经把速度预测得完全准确（$$e = 0$$），梯度依然非零。此时位置监督会把速度预测向错误方向拉偏，迫使模型牺牲速度精度去补偿积分器本身的误差。

在灵巧手抓取、手内旋转、换指这类高频接触任务中，这个问题无需重新训练即可先用数据验证。直接从 replay buffer 中取出真实的 $$(q_t, v_t, q_{t+1}, v_{t+1})$$，计算每一步的积分残差：

$$
r_t = q_{t+1} - q_t - h\big[v_t + c(v_{t+1} - v_t)\big]
$$

按无接触运动、稳定抓取、接触建立、接触解除、手内滑动与换指分别统计 $$r_t$$ 的分布，再将其 RMS 与当前世界模型的位置预测 RMSE 对比。如果两者已经处于同一量级，说明积分先验本身成了误差下限。此时可以考虑让网络额外预测一个位移残差 $$\Delta \hat{q}_{\text{res}}$$ 来补偿子步内部丢失的运动信息，不过多出来的自由度也可能削弱长程 rollout 的运动学一致性，具体取舍仍需通过实验验证。

## 回到更一般的问题

对任何由网络输出确定性算出来的派生量 $$z = g(y)$$，在决定要不要给它加额外监督时，其实都可以先问三个问题：

1. 它有没有带来原始标签里不存在的新信息？
2. 它在原始输出空间里拉回了怎样的误差度量（pullback metric）？
3. 它依赖的映射 $$g$$ 在真实数据上准不准，会不会和主监督项产生梯度冲突？

既然世界模型最终用于给 policy 提供梯度，靠人工设定的位置和速度容许误差去设定权重未必最优。顺着这个思路还可以继续追问：什么样的误差度量，才能让世界模型给出的 policy gradient 最接近真实动力学下的 policy gradient？

</div>
