# AutoResearch 插件接入指南

每位同学在 `ideas/` 下使用独立的 Python 包。控制器按配置动态加载，组合实验只需修改配置或启动参数。新实验统一从仓库根目录执行 `python -m experiments`，不加插件时运行默认策略。

## 十分钟接入一个模块

按 [README](../README.md#1-安装与数据) 安装依赖并准备数据。在 `ideas/my_memory/__init__.py` 中写入以下代码，也可以直接复制 [example_folds](../ideas/example_folds/__init__.py) 或 [example_notes](../ideas/example_notes/__init__.py) 作为起点。

```python
from experiments import Plugin


class Idea(Plugin):
    def context(self, state):
        limit = self.options.get("limit", 2)
        return {
            "recent_changes": [
                {"round": t.round, "diff": t.diff, "validation_auc": t.auc}
                for t in state.history[-limit:] if t.parent is not None
            ]
        }
```

同学只提交自己的 `ideas/my_memory/` 和需要的配置文件。名称以小写英文字母开头，后续可含小写字母、数字和下划线。入口类统一叫 `Idea`，无需登记模块名单。上例只演示接口，验证效果需要单独做对照实验。

```bash
# 查看模块、接口以及可用的特征和模型
python -m experiments --plugin my_memory --check
# 用两轮固定配置验证代码能否执行，不调用 LongCat
python -m experiments --run my-memory-smoke --rounds 2 --plugin my_memory --plugin replay
python verify_run.py runs/my-memory-smoke --validation-only
```

`--check` 会核对插件配置、接口参数和模块冲突。运行两轮后，可在 `runs/my-memory-smoke/round-02/prompt.json` 中检查 `context.extensions.my_memory`。

回放时，`replay` 只固定每轮的初始提案。后续的 `review`、训练、评分和保留决策都会实际执行。例如，注册新特征后，可以用 `review` 把特征名加入 `proposal["recipe"]["use"]`，再从当轮的 `train.py` 核对模型使用的列。

评估提示词或选父代的效果时，换用会读取这些信息的提案器。自定义 `propose` 和 `replay` 共用一个接口，只能选一个。评审插件主动调用 `chat` 时，回放也会请求模型。

## 单独实验和组合实验

下面的四组实验展示如何比较两个想法。运行前在终端设置 `LONGCAT_API_KEY`，沿用 README 的交互式读取方式。每组消耗十次候选评测，均从同一份根目录 `train.py` 起步。

```bash
python -m experiments --run control
python -m experiments --run only-memory --plugin my_memory
python -m experiments --run only-folds --plugin example_folds
python -m experiments --run memory-folds --plugin my_memory --plugin example_folds
```

默认 10 轮、LongCat-2.5、每个候选五折评估共 240 秒。可通过 `--rounds`、`--model` 和 `--timeout` 修改。需要给模块传参时，参考 [configs/example.json](../configs/example.json)，例如保存为 `configs/team.json`。

```json
{
  "plugins": [
    {"name": "my_memory", "options": {"limit": 3}},
    {"name": "example_folds"}
  ]
}
```

```bash
python -m experiments --config configs/team.json --check
python -m experiments --run team-v1 --config configs/team.json
python verify_run.py runs/team-v1 --validation-only
# 确定实验方案后，在相同参数上加 --final-test
python -m experiments --run team-v1 --config configs/team.json --final-test
python verify_run.py runs/team-v1 --refit
```

先加载配置文件中的插件，再按顺序追加命令行 `--plugin`。重复插件、冲突接口、重复特征名和模型名会在训练前报错。将随机种子、模型设置和其他研究参数写入 `options`。配置、模块输入与提示会存档，密钥通过环境变量读取。

## 生命周期和组合规则

第 0 轮评估起始模型。用 `--seed-model hist`（默认）、`logit` 或 `extra` 选择同样六个特征的预设方案，或用 `--seed-model agent` 让 LongCat 在框架提供的特征、模型和参数范围内自行设计。这个选项保存在 `manifest.json` 的 `engine.seed_model`，切换起点请换一个运行名。

`agent` 初始化时没有历史记录。系统直接向 LongCat 请求一次初始配置，已注册的特征和模型可以使用。从第 1 轮起，才会按下面的流程调用 `context`、`propose` 和 `review` 等策略接口。因此 `--plugin replay` 只替代后续提案。各组统计请求和 token 用量时，记得计入 `round-00/proposal.json` 里可能存在的初始化开销。

随后每轮按表中顺序执行。从 [Plugin 和数据结构](../experiments/__init__.py) 查看各方法的完整签名。

| 环节 | 接口 | 组合规则 |
|---|---|---|
| 加载 | `validate(rounds)`、`inputs()` | 各插件分别检查参数并声明额外依赖的项目内文件 |
| 选父代 | `choose_parent(state)` | 独占。返回一个已成功评分的历史轮号，可引用曾回退的候选。默认为当前保留方案 |
| 组织历史 | `history(state)` | 独占。返回传给 LLM 的历史列表，默认是原版摘要 |
| 增补输入 | `instructions(state)`、`context(state)` | 前者按顺序追加系统提示，后者按插件名存放在 `context.extensions` 下 |
| 生成假设 | `propose(state, system, context, chat)` | 独占。默认向 LongCat 请求一次。多角色可以在这里讨论，最终返回一个候选 |
| 评审 | `review(state, proposal, chat)` | 按配置顺序串行传递，每个评审返回完整提案 |
| 构造特征 | `feature_names()`、`features(fields)` | 成对实现。各插件独立接收原有 25 个输入列，按名称合并新列，供 `use` 和 `derive` 使用 |
| 扩充模型 | `model_bounds()`、`estimator(name, params)` | 成对实现。模型名唯一，参数按声明的数值上下界检查 |
| 诊断验证折 | `diagnostics(fields, y, p)` | 五折预测都完成后逐折调用。返回 JSON 对象，按模块名保存在 `validation["diagnostics"]`，最终测试不调用 |
| 保留或回退 | `accept(state, proposal, validation)` | 独占。返回 Python `bool`。默认只有五折平均验证 AUC 严格提升才保留 |

独占接口每种最多由一个插件实现。例如，甲选父代、乙生成提案、丙决定保留时可以同时启用。若甲乙都想决定父代，可以让一方通过 `context` 提供候选建议，再由另一方统一选择。每轮有一个 Git 父提交，其他候选可通过 `state.history` 引用。

### 模块输入与历史记录

- `state.round` 是将要评测的轮号，`state.rounds` 是总轮数。历史按轮号排序，包含第 0 轮。每项有 `round`、`parent`、`source`、`diff`、`hypothesis`、`status`、`auc`、`validation`、`seconds`、`usage` 和 `error`。失败轮的 `validation` 和 `auc` 是 `None`。
- `state.incumbent` 是上轮结束后保留的方案，`state.parent` 是本轮修改的起点。调用 `choose_parent` 时二者先指向同一方案。选择不同父代后，默认提示会额外给出 `parent`，`change.diff` 和 Git 提交以该父代为准。
- `state.parent.source` 是包含 `RECIPE = ...` 的 Python 源码。需要编辑父代配置时，先 `import ast`，再用 `ast.literal_eval(ast.parse(state.parent.source).body[0].value)` 取得字典。
- 需要逐折反馈时，从 `state.incumbent.validation["folds"]` 或某一历史轮读取。自定义诊断由 `context` 选择要发给模型的摘要。保持每折输入顺序，特征只对当前行计算，避免跨行读取未来作答。插件作为受信任的本地 Python 运行，框架对 LLM 生成的配置采用受限表达式解析。
- `chat(system, context, temperature=0.7, max_tokens=2500)` 返回文本。可用 `from experiments import parse_proposal` 解析最后一条结构化回复。提交格式为 `{"hypothesis": "...", "recipe": {"use": [...], "derive": {...}, "models": [...]}}`。格式无效可返回 `{"invalid": "原因"}`，该轮按失败计入预算。已返回的调用用量在 `proposal.json` 的 `calls` 和 `usage` 中汇总，网络重试不单独计数。
- 特征接口返回 `{列名: 一维数组}`，与输入等长且元素有限。模型范围例如 `{"my_model": {"depth": [2, 8]}}`，构造器每次返回新实例，支持 `fit(X, y)` 和按 0、1 类顺序返回两列概率的 `predict_proba(X)`。完整示例见[合成数据测试](../tests/test_experiment_evaluation.py)。

## 续跑和复现

控制器按运行名加锁。重跑相同命令时复核已有记录、Git 父提交、实际提示及保留决定。已经保存的候选提案会直接复用。插件实例可能因续跑、子进程或审计而重新创建。将需要跨轮复用的状态从 `state.history` 重建。父代选择、提示生成、选优及评估须能从相同输入得到一致结果，LLM 调用放在 `propose` 或 `review` 中。

`manifest.json` 保存原版七个文件、模块框架、启用插件目录和额外输入的哈希，以及插件顺序和选项。每个插件把代码和知识文件放进自己的目录，额外项目文件用 `inputs()` 返回仓库相对路径。不要将训练日志、缓存或随轮次变化的文件写入插件目录。改了配置或代码后使用新运行名。审计旧实验需要检出对应版本并准备相同数据。

实验日志沿用 `results.tsv`、`round-XX/`、`selection.json` 和 `best.py`。

每次搜索结束自动输出 `validation_auc.png` 和同名 PDF。确定方案后，加 `--final-test` 得到选中模型的 `test.json`，再自动补测其余有效轮次，生成 `round_test.json`、`test_auc.png` 和同名 PDF。加 `--final-test --selected-only` 可只测试选中模型。分析插件贡献时，优先比较相同轮数和预算下的验证曲线，并同时报告请求次数、总 token 与耗时。

### 迭代曲线的含义

横轴从第 0 轮种子开始，纵轴为当轮候选的五折平均 ROC-AUC。绿点表示保留，空心菱形表示回退，橙色点为选中方案。若某轮失败，图上留空并用叉号标记。测试补测失败可用原命令重试，已完成的分数会复用。

验证图对照七种基线的验证分数，测试图对照测试分数。以 `selection.json` 的 `round` 确定汇报的轮次，以 `test.json` 顶层的 `auc` 记录项目最终成绩。[基线索引](../baselines/README.md) 说明了分数来源。用 `python plot_run.py runs/team-v1 --split test` 直接重画选定实验的测试图。
