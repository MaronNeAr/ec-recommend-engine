# 提交包与复现说明

请先完整解压 ZIP，再从 `ec-recommend-engine/` 运行命令。压缩包附带仿真数据、源代码、训练日志、已训练模型以及 Word 和 PDF 报告。

| 材料 | 包内位置 |
| --- | --- |
| 图文报告 | [PDF](submission/深度强化学习_期末项目报告.pdf) · [可编辑 Word](submission/深度强化学习_期末项目报告.docx) |
| 代码使用说明 | [README](README.md)，原型操作见 [网页原型说明](06_interface_demo.md) |
| 仿真数据 | [训练用 JSON](data/simulation_data.json) · [查阅用 CSV](submission/仿真数据.csv)，240 件商品、8 个品类、600 名虚拟用户 |
| 种子 42 的基准模型与日志 | [artifacts/part3](artifacts/part3)，三种算法各有 `checkpoint.pt`、`training.csv` 和 `summary.json` |
| 扩展训练与评估 | [artifacts/part5](artifacts/part5)，包括种子 43–46 的 12 个模型及各自日志、[评估协议](artifacts/part5/protocol.json)、[逐种子数据](artifacts/part5/per_seed_metrics.csv)和[汇总](artifacts/part5/aggregate_metrics.csv) |
| 报告补充实验 | [疲劳惩罚敏感性](artifacts/report_extensions/fixed_policy_sensitivity.csv) · [反馈种子复算](artifacts/report_extensions/feedback_seed_replay.csv) · [配对反馈方差](artifacts/report_extensions/paired_feedback_variance.csv) · [主偏好分组](artifacts/report_extensions/preference_cohorts.csv) · [会话分段](artifacts/report_extensions/session_phase_metrics.csv) |
| 图表与截图 | [五种子训练曲线](artifacts/part5/training_curves.svg)、[报告图 2](artifacts/part7/recommendation_comparison.png)、[网页推荐对比](artifacts/part6/demo_comparison.png)、[训练回放](artifacts/part6/demo_training.png)、[学堂在线课程成绩页](artifacts/part7/xuetangx_course_score.png) |
| 运行截图与视频 | [实际运行截图](artifacts/part8/screenshots/)、[全过程演示（2 分 34 秒）](artifacts/part8/项目全过程演示.mp4) |
| 文件校验 | `SHA256SUMS`，以包内项目根目录为相对路径起点 |

## 先验收与演示

项目训练使用 Python 3.12 和 PyTorch 2.9.1。在 macOS 或 Linux 终端中执行以下命令。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python validate_environment.py
python -m unittest -v
python run_evaluation.py --output-dir reproduced/evaluation
```

环境验证和测试会检查重置、随机种子、疲劳、动作掩码、PPO-Clip 梯度及评估指标。评估入口加载包内 checkpoint，重新生成汇总、逐种子数据和协议。复测输出写在 `reproduced/evaluation/`，包内原始结果保存在 `artifacts/part5/`。

运行 `python run_report_extensions.py --output-dir reproduced/report_extensions` 可重算报告中的补充实验。脚本加载原有 15 个 checkpoint，复现原始反馈种子的评估值，再对固定曝光路径改变疲劳惩罚或反馈种子，计算配对反馈差的方差，并按主偏好和会话步骤分段汇总。

```sh
python demo_server.py
```

打开 [本地实验台](http://127.0.0.1:8765/) 即可操作 Top-5 对比、商品曝光和训练回放。安装好训练依赖后，训练、评估和网页均直接读取本地文件。若端口已占用，可执行 `python demo_server.py --port 8766`。

演示视频使用本次复跑的终端输出和真实浏览器操作。训练阶段按种子 42 依次重训三种算法，评估阶段使用本次重训的三份模型和其余四个归档种子的模型。[复核截图](artifacts/part8/screenshots/07_replay_check.png)记录本次输出和归档文件的比较结果。

## 从头复跑

本次协议使用 480 名训练用户与 120 名留出用户，划分种子为 2026，点击反馈种子为 2027。三种算法在每个训练种子下均运行 120 次更新，每次 12 个完整的 20 步会话，共 28,800 步。以下流程写入独立目录。

```sh
python train.py --algorithm all --seed 42 --output-dir reproduced/seed42
for seed in 43 44 45 46; do
  python train.py --algorithm all --seed "$seed" --output-dir "reproduced/seeds/$seed"
done
python run_evaluation.py --seed42-dir reproduced/seed42 --seed-runs reproduced/seeds \
  --output-dir reproduced/evaluation
```

绘图需要额外安装 `reportlab==4.4.9`。项目已附带生成图，无需安装绘图依赖即可验收其余内容。

```sh
python -m pip install reportlab==4.4.9
python plot_training.py --runs reproduced/seed42 --extra-runs reproduced/seeds/* \
  --output reproduced/training_curves.svg
```

商品数据源自 Daqing Chen（2015）的 UCI [Online Retail](https://doi.org/10.24432/C5BW33)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。项目使用公开工作簿表头后的前 12,000 条交易记录生成商品目录和合成用户，点击由仿真器生成。包内附带派生数据。若需要从源工作簿重建数据，请按 [README 的数据生成步骤](README.md#从原始工作簿重新生成) 操作。

## 打包与校验

若需要按修改后的报告重新打包，保留两份报告的原文件名，在项目目录执行以下命令。

```sh
python package_submission.py
python package_submission.py --verify 'submission/电商推荐引擎_提交包.zip'
```

解压包也可以独立核验。在项目目录运行 `shasum -a 256 -c SHA256SUMS`，或使用 Linux 常见的 `sha256sum -c SHA256SUMS`。
