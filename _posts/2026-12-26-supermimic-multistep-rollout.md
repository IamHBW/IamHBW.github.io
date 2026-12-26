---
layout: post
title: "Thoughts on SuperMimic (2): Why Is Multi-Step Rollout Supervised This Way?"
title_zh: "对supermimic的思考（2）：多步rollout，为什么是这么监督的？"
date: 2026-12-26 10:50:00+0800
description: "Unpacking trajectory-level composite-function alignment in SuperMimic's 8-step autoregressive rollout, the error-compensation effect, and its connection to the Jacobian pullback metric."
description_zh: "拆解 SuperMimic 8 步自回归 rollout 的轨迹级复合函数对齐、误差补偿效应，以及与 Jacobian pullback metric 的联系。"
tags: [world-models, robotics, supermimic]
categories: []
related_posts: true
---

<div class="lang-en" markdown="1">

In the 8-step world model loss of SuperMimic (§3.2 of the paper), there is a detail worth a closer look: the ground-truth $$s_j$$ is produced from the true preceding state and the true action, while the predicted $$\hat{s}_j$$ is produced from the model's own "imagined" preceding state paired with the true action. The input states already differ, so why is it still valid to pair $$\hat{s}_j$$ with $$s_j$$ directly in the loss?

## A label mismatch per step, composite-function alignment per trajectory

Denote the true dynamics by $$f$$ and the world model by $$f_\omega$$. Starting from the same initial state $$s_0$$ and unrolling the action sequence $$(a_0, a_1, \dots, a_7)$$ recorded in the replay buffer:

$$
s_1 = f(s_0, a_0),\quad s_2 = f(s_1, a_1)
$$

$$
\hat{s}_1 = f_\omega(s_0, a_0),\quad \hat{s}_2 = f_\omega(\hat{s}_1, a_1)
$$

Supervision at the first step is uncontroversial: both functions receive exactly the same input. At the second step, though, as soon as $$\hat{s}_1 \neq s_1$$, treating it as standalone one-step dynamics supervision means the proper ground truth for $$f_\omega(\hat{s}_1, a_1)$$ should be $$f(\hat{s}_1, a_1)$$, whereas the paper uses $$f(s_1, a_1)$$ as the label. From a one-step viewpoint, this really is a label mismatch.

But once two consecutive dynamics calls are composed into a single function $$F^{(2)}$$, the inputs line up again:

$$
s_2 = F^{(2)}(s_0, a_0, a_1) = f\big(f(s_0, a_0), a_1\big)
$$

$$
\hat{s}_2 = F_\omega^{(2)}(s_0, a_0, a_1) = f_\omega\big(f_\omega(s_0, a_0), a_1\big)
$$

The two composite functions take exactly the same inputs. Extending to 8 steps, training is really fitting the following eight maps with one shared set of parameters $$\omega$$:

| Loss term                         |            Map actually being fitted            |
| :-------------------------------- | :---------------------------------------------: |
| $$\lVert\hat{s}_1 - s_1\rVert^2$$ |         $$(s_0, a_0) \longmapsto s_1$$          |
| $$\lVert\hat{s}_2 - s_2\rVert^2$$ |       $$(s_0, a_0, a_1) \longmapsto s_2$$       |
| $$\cdots$$                        |                   $$\cdots$$                    |
| $$\lVert\hat{s}_8 - s_8\rVert^2$$ | $$(s_0, a_0, a_1, \dots, a_7) \longmapsto s_8$$ |

In other words, multi-step training learns a trajectory-generating function $$F_\omega : (s_0, a_{0:7}) \mapsto (s_1, s_2, \dots, s_8)$$, with the architecture constrained to repeated calls of a single one-step dynamics model. Viewed at the trajectory level, the inputs and outputs of every term are aligned.

## A hidden effect: a second error is allowed to compensate for the first

This trajectory-level pairing has a side effect worth noting: it lets the world model cancel an earlier mistake by making another one.

Take an extreme example. Suppose the true dynamics are $$s_{t+1} = s_t + a_t$$, the initial state is $$s_0 = 0$$, and $$a_t = +1$$ is applied twice in a row:

| Time / metric              | Ground truth  |            Model A            |               Model B               |
| :------------------------- | :-----------: | :---------------------------: | :---------------------------------: |
| $$t = 0 \to 1 \to 2$$      | `0 -> 1 -> 2` |       `0 -> 1.1 -> 2.1`       |          `0 -> 1.1 -> 2.0`          |
| Actual increment at step 2 |    `+1.0`     | `+1.0` (matches true physics) | `+0.9` (deviates from true physics) |
| Total two-step MSE loss    |       -       |             0.02              |                0.01                 |

At the second step, Model A starts from 1.1 and adds 1, exactly following the true dynamics; Model B adds only 0.9, violating the true dynamics but landing right back on 2.0. Under the multi-step loss, the optimizer actually prefers Model B.

This matches an observation in §3.3 of the SuperMimic paper: autoregressive training gives the world model the ability to correct its own prediction errors. Of course, with unlimited model capacity, enough data, and a deterministic, fully observable system, the true dynamics $$f$$ itself drives the loss of every step to zero simultaneously. The trade-off above, "sacrificing local physics to pull the global trajectory back", mainly arises when the model has approximation error.

## Connection to the pullback metric in the previous post

This formulation has the same kind of structure as the pullback metric discussed in the previous post.

Define the one-step local dynamics approximation error $$\delta_t = f_\omega(s_t, a_t) - f(s_t, a_t)$$ and the trajectory prediction error $$e_t = \hat{s}_t - s_t$$. A first-order Taylor expansion of the world model gives:

$$
e_{t+1} \approx \underbrace{\frac{\partial f_\omega}{\partial s_t}}_{A_t} e_t + \delta_t
$$

Unrolling three steps gives $$e_1 = \delta_0$$, $$e_2 \approx A_1 \delta_0 + \delta_1$$, $$e_3 \approx A_2 A_1 \delta_0 + A_2 \delta_1 + \delta_2$$. The three-step multi-step loss is therefore approximately:

$$
\mathcal{L} \approx \|\delta_0\|^2 + \|A_1 \delta_0 + \delta_1\|^2 + \|A_2 A_1 \delta_0 + A_2 \delta_1 + \delta_2\|^2
$$

In the previous post, position supervision reshaped the velocity-error metric through the linear integration matrix $$A$$; here, multi-step rollout reshapes the weighting of one-step prediction errors $$\delta_t$$ through the dynamics Jacobians $$A_t$$, again introducing cross terms across time steps. A small error that the dynamics will strongly amplify later is penalized heavily; conversely, an error that naturally decays later receives very little extra penalty. Errors from different time steps can even cancel each other as they propagate.

In contact-rich tasks like dexterous manipulation, the difference is very concrete: the same 1 mm fingertip position error has almost no consequence in free space, but right before contact is made it can change the entire subsequent trajectory of the object. A multi-step loss at least has a chance to tell these two 1 mm errors apart.

In short, a one-step loss measures local dynamics approximation error, while a multi-step loss measures the consequences of those local errors after they propagate through the dynamics.

</div>

<div class="lang-zh" lang="zh-CN" markdown="1">

在 SuperMimic 原文 §3.2 的 8 步 world model loss 中，有一个值得细究的细节：真实轨迹中的 $$s_j$$ 由真实前序状态和真实动作推出，而预测轨迹中的 $$\hat{s}_j$$ 由模型自身“想象”出的前序状态搭配真实动作推出。两者的输入状态已经不同，为什么依然可以直接将 $$\hat{s}_j$$ 与 $$s_j$$ 配对计算 loss？

## 单步看是标签错配，轨迹看是复合函数对齐

记真实动力学为 $$f$$，世界模型为 $$f_\omega$$。从同一个初始状态 $$s_0$$ 出发，固定 replay buffer 里记录的动作序列 $$(a_0, a_1, \dots, a_7)$$ 展开：

$$
s_1 = f(s_0, a_0),\quad s_2 = f(s_1, a_1)
$$

$$
\hat{s}_1 = f_\omega(s_0, a_0),\quad \hat{s}_2 = f_\omega(\hat{s}_1, a_1)
$$

第一步的监督没有争议，两个函数的输入完全一致。但到了第二步，只要 $$\hat{s}_1 \neq s_1$$，若将这一步视作独立的单步动力学监督，$$f_\omega(\hat{s}_1, a_1)$$ 严格对应的 ground truth 应当是 $$f(\hat{s}_1, a_1)$$，而论文给出的标签却是 $$f(s_1, a_1)$$。在单步视角下，这确实属于标签错配。

但只要把连续两步动力学调用合成一个复合函数 $$F^{(2)}$$，输入就重新对齐了：

$$
s_2 = F^{(2)}(s_0, a_0, a_1) = f\big(f(s_0, a_0), a_1\big)
$$

$$
\hat{s}_2 = F_\omega^{(2)}(s_0, a_0, a_1) = f_\omega\big(f_\omega(s_0, a_0), a_1\big)
$$

两个复合函数的输入完全一样。推广到 8 步，整个训练过程其实是用同一套参数 $$\omega$$，同时拟合下面八个映射：

| 监督项                            |                 实际拟合的映射                  |
| :-------------------------------- | :---------------------------------------------: |
| $$\lVert\hat{s}_1 - s_1\rVert^2$$ |         $$(s_0, a_0) \longmapsto s_1$$          |
| $$\lVert\hat{s}_2 - s_2\rVert^2$$ |       $$(s_0, a_0, a_1) \longmapsto s_2$$       |
| $$\cdots$$                        |                   $$\cdots$$                    |
| $$\lVert\hat{s}_8 - s_8\rVert^2$$ | $$(s_0, a_0, a_1, \dots, a_7) \longmapsto s_8$$ |

换句话说，多步训练学的是一个轨迹生成函数 $$F_\omega : (s_0, a_{0:7}) \mapsto (s_1, s_2, \dots, s_8)$$，只是网络结构被限制成同一个单步动力学模型的递归调用。从轨迹整体来看，每一项的输入和输出都是对齐的。

## 隐含效应：允许用第二个错误补偿第一个错误

这种轨迹级配对带来了一个值得注意的副作用：它会允许世界模型通过再犯一个错误，去抵消前面犯下的错误。

举个极端的例子。假设真实动力学是 $$s_{t+1} = s_t + a_t$$，初始状态 $$s_0 = 0$$，连续执行两次 $$a_t = +1$$：

| 时刻 / 指标           |   真实轨迹    |         模型 A         |         模型 B         |
| :-------------------- | :-----------: | :--------------------: | :--------------------: |
| $$t = 0 \to 1 \to 2$$ | `0 -> 1 -> 2` |   `0 -> 1.1 -> 2.1`    |   `0 -> 1.1 -> 2.0`    |
| 第 2 步实际增量       |    `+1.0`     | `+1.0`（符合真实物理） | `+0.9`（偏离真实物理） |
| 两步总 MSE loss       |       -       |          0.02          |          0.01          |

第二步中，模型 A 从 1.1 出发加上 1，完全符合真实动力学；模型 B 只加了 0.9，违背了真实动力学，却正好把状态拉回 2.0。按 multi-step loss 计算，优化器反而更偏好模型 B。

这也与 SuperMimic 原文 §3.3 的观察吻合：自回归训练使世界模型具备了修正自身预测误差的能力。当然，如果模型容量无限、数据充分，且系统确定、完全可观测，真实的动力学 $$f$$ 本身就能使所有步的 loss 同时归零。上面这种“牺牲局部物理换取全局拉回”的权衡，主要出现在模型存在近似误差的场景中。

## 和上篇 pullback metric 的联系

这个写法和上一篇讨论的 pullback metric 其实是同一类结构。

定义单步局部动力学近似误差 $$\delta_t = f_\omega(s_t, a_t) - f(s_t, a_t)$$，以及轨迹预测误差 $$e_t = \hat{s}_t - s_t$$。对世界模型做一阶泰勒展开：

$$
e_{t+1} \approx \underbrace{\frac{\partial f_\omega}{\partial s_t}}_{A_t} e_t + \delta_t
$$

往后展开三步，得到 $$e_1 = \delta_0$$，$$e_2 \approx A_1 \delta_0 + \delta_1$$，$$e_3 \approx A_2 A_1 \delta_0 + A_2 \delta_1 + \delta_2$$。于是三步 multi-step loss 近似为：

$$
\mathcal{L} \approx \|\delta_0\|^2 + \|A_1 \delta_0 + \delta_1\|^2 + \|A_2 A_1 \delta_0 + A_2 \delta_1 + \delta_2\|^2
$$

上一篇中，位置监督通过线性积分矩阵 $$A$$ 重塑了速度误差的度量；这里，多步 rollout 通过动力学 Jacobian $$A_t$$ 重塑了单步预测误差 $$\delta_t$$ 的权重，同样引入了跨时间步的交叉项。如果一个小误差在未来会被动力学剧烈放大，它会受到很重的惩罚；反过来，未来会自然衰减的误差受到的额外惩罚就很轻。不同时刻的误差甚至可以在传播过程中相互抵消。

在灵巧手这类高频接触任务中，这种区别非常直接：指尖位置同样偏差 1 mm，在自由空间里几乎没有后果，但在即将建立接触的瞬间，后续整个物体的运动轨迹可能都会改变。Multi-step loss 至少有机会将这两种 1 mm 区分开来。

简言之，one-step loss 衡量的是局部动力学近似误差，而 multi-step loss 衡量的是这些局部误差经过动力学传播之后造成的后果。

</div>
