# AutoResearch-KT

在 ASSISTments 2009 上做知识追踪（Knowledge Tracing, KT）。给定学生过去的作答记录和当前题目，模型预测这次答对的概率。项目用十轮实验比较不同自动科研策略对预测效果的影响。

AutoResearch Agent 包含负责设计实验的 **LongCat** 和本地实验程序。LongCat 根据当前方案与验证反馈选择特征、模型和参数。本地程序训练候选、计算 ROC-AUC、决定保留或回退，最后生成曲线。开发新策略可以直接使用[七种基线的复测分数](baselines/scores.json)。

📖 [项目指导手册（PDF）](docs/AutoResearch-Guidebook.pdf)

手册介绍了知识追踪任务、基线实验结果、环境配置、AutoResearch 运行流程以及自定义改进模块的方法。

## 1. 安装与数据

以下命令使用 Bash、Git 和 Python 3.12，在 Linux 或 WSL 下运行。默认实验使用 CPU。

```bash
git clone https://github.com/Liusuthu/AutoResearch-KT.git
cd AutoResearch-KT
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
python prepare.py
```

`prepare.py` 下载 ASSISTments 2009–2010 Skill Builder 的 **corrected collapsed** 数据，核对 SHA-256 后按学生划分。原始作答与中间文件仅存放在本地。下载受限时可从 [ASSISTments 数据发布页](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010) 获取同一版本，解压后运行 `python prepare.py --raw /path/to/skill_builder_data_corrected_collapsed.csv`。

| 本地文件 | 学生数 | 计分作答 | 用途 |
|---|---:|---:|---|
| `data/private/dev.npz` | 3,082 | 225,879 | 五折训练及验证 |
| `data/private/test.npz` | 770 | 52,272 | 选定方案后测试 |

## 2. 离线复现

准备好数据后，先用固定配置训练种子模型和第一轮候选，无需 API 密钥。

```bash
python -m experiments --run demo --rounds 1 --plugin replay
python verify_run.py runs/demo --validation-only
```

验证 AUC 应从约 0.76531 提升至 0.76986。查看 `runs/demo/validation_auc.png`。完整复现使用 [十组固定配置](ideas/replay/recipes.json)，依次在本地训练和评分。

```bash
python -m experiments --run replay-10 --rounds 10 --plugin replay --final-test
python verify_run.py runs/replay-10
```

## 3. LongCat 自主探索

在 [LongCat 平台](https://longcat.chat/platform/docs/zh/) 获取 API 密钥。单独运行下一行，在终端隐藏输入提示后粘贴密钥并回车。密钥只通过环境变量传入。

```bash
read -rsp "LongCat API key: " LONGCAT_API_KEY
```

```bash
echo
export LONGCAT_API_KEY
python -m experiments --run first-idea --rounds 1
```

查看 `runs/first-idea/round-01/` 下的提案、特征改动与验证结果。以下命令开启独立的十轮搜索并绘图。每次自主探索的提案和成绩可能不同。

```bash
python -m experiments --run search-10 --rounds 10 --final-test
unset LONGCAT_API_KEY
```

- 第 0 轮默认用梯度提升树 `hist`。可用 `--seed-model logit`、`extra` 或 `agent` 换成逻辑回归、极端随机树或由 LongCat 设计起点。`agent` 额外请求一次模型，回放仅覆盖第 1 至 10 轮。
- 默认提案模型是 `LongCat-2.5`，通过 `--model` 更换。每轮五折评测默认共限时 240 秒，可用 `--timeout` 调整。
- 中断后执行原命令即可续跑。改变插件、起点或轮数时使用新的 `--run` 名称。实验文件保存在本地 `runs/<运行名>/`。

## 4. 结果与评测

采用 [pyKT](https://proceedings.neurips.cc/paper_files/paper/2022/file/75ca2b23d9794f02a92449af65a57556-Paper-Datasets_and_Benchmarks.pdf) 的学生划分，种子为 1024。每段最多 200 题，从第 2 题起计分，同一题的多个知识点只计一次。默认仅在五折平均验证 AUC 提升时保留候选。最终分数取五个折模型在同一测试集上各自 AUC 的均值。

| 输出 | 内容 |
|---|---|
| `results.tsv`、`validation_auc.png` 和同名 PDF | 每轮候选的验证结果、保留决策与曲线 |
| `selection.json`、`best.py` | 验证选中的轮次和模型配置 |
| `test.json` | 使用 `--final-test` 后生成，顶层 `auc` 为最终成绩 |
| `test_auc.png` 和同名 PDF | 选定模型后补测其他有效候选，绘制与测试基线对比的曲线 |

下表是统一设置下的一次十轮调试示例和七种基线的本地复测结果。曲线图按数据划分读取对应列，虚线表示基线。只需要最终测试分数时可以加 `--final-test --selected-only`，跳过其他候选的补测与测试曲线。

| 方法 | 验证 AUC | 测试 AUC |
|---|---:|---:|
| KTST (mean) | 0.78977 | 0.79722 |
| **AutoResearch 第 10 轮** | **0.78309** | **0.79310** |
| AKT | 0.78397 | 0.79011 |
| DisKT | 0.77549 | 0.78505 |
| DenoiseKT | 0.77315 | 0.78250 |
| Best-LR | 0.76814 | 0.77962 |
| FoLiBiKT | 0.76362 | 0.77219 |
| QIKT | 0.76384 | 0.77214 |

基线复现命令、依赖和来源见[基线说明](baselines/README.md)。

## 5. 改进 AutoResearch

在 `ideas/<名称>/__init__.py` 中定义 `Idea(Plugin)`，只实现要改变的接口。可复制 [example_folds](ideas/example_folds/__init__.py) 来修改反馈内容，或参考 [example_notes](ideas/example_notes/__init__.py) 调整提示词。先检查配置，再用固定候选测试两个插件能否一起运行。

```bash
python -m experiments --config configs/example.json --check
python -m experiments --run combined --rounds 2 --plugin example_notes --plugin example_folds --plugin replay
python -m unittest discover -s tests
```

用 LongCat 评估新策略时，先配置密钥，去掉 `--plugin replay` 并使用新运行名。可多次传入 `--plugin`。每个 `choose_parent`、`history`、`propose` 或 `accept` 接口最多由一个插件接管，冲突会在训练前提示。详见[插件接口及组合示例](docs/experiments.md)。

## 6. 仓库结构

| 位置 | 功能 |
|---|---|
| [prepare.py](prepare.py) · [features.py](features.py) | 获取数据、划分学生、构造历史特征 |
| [program.md](program.md) · [train.py](train.py) | 研究指令与默认种子模型 |
| [experiments/](experiments/) · [research.py](research.py) | 迭代控制、模型调用、插件加载、候选版本管理 |
| [ideas/](ideas/) · [configs/](configs/) | 独立插件、十轮复现配置和插件组合 |
| [evaluate.py](evaluate.py) · [score.py](score.py) | 特征及模型检查、训练与评分 |
| [baselines/](baselines/) · [plot_run.py](plot_run.py) | 七种基线实现、汇总分数与自动出图 |
| [verify_run.py](verify_run.py) · [tests/](tests/) | 运行记录核验与自动测试 |

本项目基于 [karpathy/autoresearch](https://github.com/karpathy/autoresearch/tree/228791fb499afffb54b46200aca536f79142f117) 改造，沿用研究指令、候选文件、验证反馈与 Git 历史机制。
