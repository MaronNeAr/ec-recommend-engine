# 电商推荐仿真环境

环境按 [问题建模](01_problem_model.md) 运行。每步推荐一件商品，根据当前兴趣、商品质量分和品类疲劳抽样点击。每次曝光增加该品类的疲劳，其他品类的疲劳随时间衰减。同一会话内不会重复曝光同一件商品，默认 20 步结束。

## 运行与验证

项目内已附带 [仿真数据](data/simulation_data.json)，包含 240 件商品、8 个品类和 600 名虚拟用户。使用 Python 3.10 或更新版本即可离线运行。

```sh
python3 validate_environment.py
python3 -m unittest -v test_environment
```

第一条命令核对商品数量、用户档案和品类覆盖，比较连续推荐同类商品与切换品类对同一件商品点击概率的影响，并用相同种子复跑一场 20 步会话。单元测试另外检查已曝光商品屏蔽、排序、重置和非法动作后的随机流。

## 环境接口

```python
from environment import RecommendationEnv

env = RecommendationEnv.from_json("data/simulation_data.json")
state = env.reset("U0001", seed=42)
for _ in range(env.horizon):
    item_id = env.available_items()[0]
    state, reward, terminated = env.step(item_id)
    if terminated:
        break
```

- `state.interests` 和 `state.fatigue` 的下标顺序与 `env.categories` 一致。`state.exposed_items` 记录当前会话的曝光，`state.step` 记录已完成的步数。
- `env.item_ids` 是固定排序的完整商品 ID 元组，可用于把策略输出的下标映射到商品。`env.available_items()` 给出当前合法动作。
- `env.rank(scores, k)` 把候选商品按策略分数排序并取前 `k` 件，同分时按商品 ID 排序。`env.relevance()` 提供当前候选的点击概率，可作为 NDCG 的相关性增益。这两个接口只读取当前状态。
- `seed` 控制当前会话的点击抽样。同一数据、用户、种子和动作序列会得到相同的状态和奖励。每次 `reset` 都会清空该会话的曝光与疲劳。

## 数据来源和生成规则

数据来自 Daqing Chen（2015）发布的 UCI [Online Retail](https://archive.ics.uci.edu/dataset/352/online%2Bretail)，DOI 为 `10.24432/C5BW33`，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。使用工作簿表头后的前 12,000 条记录，对应 2010 年 12 月 1 日至 6 日。JSON 的 `source` 部分记录了使用的列及其有序行内容的 SHA-256。

1. 保留正常发票、有效商品编码、非空商品名、可识别买家、正数量和正单价的记录。对同一 SKU 采用出现次数最多的规范化商品名，据标题关键词划分品类。同一标题命中多个规则时采用第一个规则，未匹配商品不纳入目录。
2. 每类按独立买家数选择前 30 件。将选中商品的买家数取 `log1p`，再按品类映射到 `[0.35, 0.95]`，作为仿真质量分。该分数是购买热度的代理变量。
3. 按品类独立买家数的平方根抽取主偏好，排除主偏好后抽取次偏好。固定种子生成各用户的兴趣值，主偏好取 `[0.75, 0.95]`，次偏好取 `[0.52, 0.72]`，其余品类取 `[0.15, 0.50]`。虚拟用户与源数据买家没有一对一映射，仿真 JSON 只包含商品字段、聚合统计和合成档案。

商品均衡抽样便于覆盖不同品类。源数据是一个较短的礼品零售交易切片，缺少曝光和点击记录。当前点击概率、疲劳参数和合成兴趣属于仿真假设，验证脚本检查数据多样性和环境机制。

## 从原始工作簿重新生成

从 [UCI 官方 ZIP](https://archive.ics.uci.edu/static/public/352/online+retail.zip) 解压出 `Online Retail.xlsx`。仅重新生成数据时需要安装 `openpyxl`。

```sh
python3 -m pip install openpyxl==3.1.5
python3 prepare_data.py "Online Retail.xlsx" --seed 42 --output data/simulation_data.json
```

## 训练三种算法

使用 Python 3.12 和 PyTorch 2.9.1 可复跑 [第三部分的训练](03_algorithm_training.md)。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --algorithm all
```

默认将日志、参数摘要和 checkpoint 写入 `artifacts/part3/<算法>/`。`--algorithm` 也接受 `actor_critic`、`ppo`、`trpo`。复跑到新目录时可指定 `--output-dir`。

如需从日志重新生成平均回报与策略熵曲线，可以单独安装绘图依赖。

```sh
python -m pip install reportlab==4.4.9
python plot_training.py
```

后续评估可通过 `rl_core.load_checkpoint(path, env)` 加载模型。使用 `rl_core.encode_state(env, state)` 得到观测和动作掩码，再调用 `model.policy_logits(observation, mask)` 获取按 `env.item_ids` 排列的分数。

## PPO-Clip 关键算子

[第四部分的算子说明](04_ppo_clip_operator.md) 包含激活条件、数值例子和训练日志口径。安装训练依赖后，可运行 `python -m unittest -v test_ppo_clip` 验证损失、梯度和触发比例。PPO 训练进度中的 `clip` 和日志中的 `ppo_clip_fraction` 都记录实际触发比例。

## 实验评估

[第五部分的实验报告](05_experiment_evaluation.md) 记录了五个训练种子在同一批留出用户上的平均奖励、NDCG@10、品类多样性和覆盖率。安装训练依赖后运行 `python run_evaluation.py`，即可用已保存的 checkpoint 重新生成 [逐种子明细](artifacts/part5/per_seed_metrics.csv) 和 [汇总表](artifacts/part5/aggregate_metrics.csv)。

## 网页原型

安装训练依赖后，运行 `python demo_server.py` 并打开 [本地实验台](http://127.0.0.1:8765/)。网页可以对比两种算法对同一状态的 Top-5 推荐、模拟商品曝光并回放历史训练曲线。[启动与演示说明](06_interface_demo.md) 列出了操作步骤。

## 期末提交材料

[提交与复现清单](SUBMISSION.md) 汇总了报告、数据、模型和实验结果。[项目报告正文](07_final_report.md) 可与 `submission/` 中的 Word、PDF 对照阅读。编辑最终报告后，运行 `python package_submission.py` 可以重新生成 ZIP 和包内文件校验清单。
