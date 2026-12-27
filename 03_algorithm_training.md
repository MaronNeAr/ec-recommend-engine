# 三种算法的实现与训练

本阶段在 [仿真环境](environment.py) 中训练 Actor-Critic、PPO 和 TRPO。三种算法使用相同的网络结构和交互预算。第三种选择 TRPO，它通过实际 KL 约束和回溯控制策略更新幅度。[^trpo]

## 共享网络与训练设置

[网络与状态编码](rl_core.py) 以 257 维状态作为输入，包括 8 维基础兴趣、8 维品类疲劳、1 维会话进度和 240 维曝光标记。Actor 和 Critic 分别使用两层宽 64 的 Tanh 网络。Actor 输出每类商品的基准分，以及基础兴趣、疲劳和商品质量的三个共享系数，组合成每件商品的分数。已曝光的商品被屏蔽，合法动作按分类分布采样。Critic 预测当前状态的标量价值。

600 名虚拟用户按固定种子划分为 480 名训练用户和 120 名留出用户。每次更新采集 12 个完整会话，每个会话 20 步，累计更新 120 次。每种算法共交互 28,800 步，训练种子为 42，用户划分种子为 2026，折扣因子为 0.99，策略熵系数为 0.01，价值网络 Adam 学习率为 0.001。

| 算法 | 核心更新 | 关键超参数 |
| --- | --- | --- |
| [Actor-Critic](algorithms/actor_critic.py) | 以单步 TD 误差 `r + γ(1−done)V(s′) − V(s)` 加权采样动作的对数概率。价值网络拟合单步 TD 目标。 | Actor Adam 学习率 `0.001`，每批更新一次。 |
| [PPO](algorithms/ppo.py) | 用 GAE 估计优势，比较 `ratio × A` 和 `clamp(ratio, 1−ε, 1+ε) × A`，最大化两者中的较小值。训练日志记录裁剪实际改变代理目标的样本比例。[^ppo] | Actor Adam 学习率 `0.001`，`ε=0.2`，`λ=0.95`，每批使用 4 轮小批次更新，批大小 128。 |
| [TRPO](algorithms/trpo.py) | 用重要性比率构造代理目标，计算旧策略到新策略的精确分类 KL。通过 Hessian 向量积和共轭梯度找更新方向，回溯接受满足 KL 上限且代理目标改善的参数。 | `max_kl=0.01`，阻尼 `0.1`，最多 10 次共轭梯度迭代和 10 次候选步长尝试，回溯系数 `0.5`，`λ=0.95`。价值网络每批更新 4 轮，批大小 128。 |

## 训练产物

每个算法目录包含 `training.csv`、`summary.json` 和 `checkpoint.pt`，见 [训练产物目录](artifacts/part3)。CSV 中的 `mean_episode_return` 是每会话平均点击数，`mean_step_reward` 是平均每步奖励，`mean_policy_entropy` 是每步分类策略熵的均值，单位为 nat。[平均回报与策略熵曲线](artifacts/part3/training_curves.svg) 直接根据在线交互日志生成。

下表是种子 42 的加载验证基准。训练前后在同一批 120 名留出用户上分别运行一次贪心会话，采用固定且一致的反馈种子。一次会话最多 20 次点击。

| 算法 | 训练前平均点击／会话 | 训练后平均点击／会话 | 训练后每步平均奖励 |
| --- | ---: | ---: | ---: |
| Actor-Critic | 4.725 | 11.617 | 0.5808 |
| PPO | 4.725 | 11.708 | 0.5854 |
| TRPO | 4.725 | 12.008 | 0.6004 |

PPO 的裁剪在 120 次更新中的 112 次实际生效，单次更新的最高触发比例为 8.23%。TRPO 的最大实测 KL 为 0.005405。表中结果来自一次训练及其留出验证，算法排序需要后续的多种子实验和完整推荐指标支撑。

[^ppo]: Schulman et al. (2017), [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
[^trpo]: Schulman et al. (2015), [Trust Region Policy Optimization](https://proceedings.mlr.press/v37/schulman15.html).
