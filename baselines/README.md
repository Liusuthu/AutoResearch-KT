# 七种知识追踪基线

AutoResearch 直接读取 [scores.json](scores.json) 中的对照分数。开发插件或绘制对比图时，无需重跑这些模型。

## 可选复现步骤

在仓库根目录按 [主 README](../README.md) 准备数据。所有基线都使用相同的 ASSISTments 2009 学生划分和题目级评分。训练和测试在本地完成，无需 LongCat 密钥。

**Best-LR** 使用 CPU 和主项目依赖。训练时按五折平均验证 AUC 选择正则化参数，参考实验选中了 `C=1`。

```bash
python baselines/bestlr/run.py train
python baselines/bestlr/run.py test
```

**六种深度模型** 使用 PyTorch。下面的命令会依次运行全部六种方法，也可以只运行目标方法。默认使用 CUDA，使用 CPU 时在每条训练和测试命令后加 `--device cpu`。

```bash
python -m pip install '.[baselines]'
for model in ktst diskt denoisekt qikt; do
  python "baselines/$model/run.py" train
  python "baselines/$model/run.py" test
done
for model in akt folibikt; do
  python baselines/attention/run.py train "$model"
  python baselines/attention/run.py test "$model"
done
```

`train` 在开发集上训练五折，按验证 AUC 保存每折模型。`test` 分别计算五个模型在同一测试集上的 AUC，再取均值。结果保存在各自目录的 `runs/result.json`，AKT 和 FoLiBiKT 分别写入 `attention/runs/akt/` 和 `attention/runs/folibikt/`。重新运行不会改写 `scores.json`。硬件和数值精度差异可能影响重跑分数。

## 实现与配置

| 方法 | 入口 | 参考实验配置 |
| --- | --- | --- |
| Best-LR | [bestlr](bestlr/run.py) | 稀疏逻辑回归，Newton-CG，六个 C 值热启动 |
| KTST (mean) | [ktst](ktst/run.py) | 作者公布的五折参数，知识点向量取均值 |
| AKT | [attention](attention/run.py) | 作者配置，学习率 0.00001，批大小 24 |
| FoLiBiKT | [attention](attention/run.py) | 学习率 0.001，批大小 64 |
| DisKT | [diskt](diskt/run.py) | dropout 0.2，学习率 0.001 |
| DenoiseKT | [denoisekt](denoisekt/run.py) | 两层，隐藏维度 128，学习率 0.0001 |
| QIKT | [qikt](qikt/run.py) | 作者公布的五折参数，使用 IRT 输出层 |

Best-LR 按[作者的特征定义](https://github.com/theophilegervet/learner-performance-prediction/tree/a7ae193aa6957003a764aed7c95b07666fd4f1da)实现。深度模型及配置分别改编自 [pyKT](https://github.com/pykt-team/pykt-toolkit/tree/ccbaf37b07e3e7ff7b2415475b2faacb967d54ea)、[DisKT](https://github.com/zyy-2001/DisKT/tree/89b742243cc03dbd33ebeaf724ba3b9a04edbd28) 和 [KT Set Transformers](https://github.com/kainbr/kt_set_transformers/tree/e6331a6f45e597f286d1272fbb96e7bb67bcaa52)。各目录保留对应的 MIT 许可证。
