# qevasion-clarity-transfer

对话问答回避检测与 QNLI 跨场景迁移实验流程。在 QEvasion 数据集上做回答清晰度三分类（Clear Reply / Ambivalent Reply / Clear Non-Reply），比较 TF-IDF、Sentence-Transformer 两类基线与微调 RoBERTa；再把 QEvasion 上训练好的句对分类器迁移到 QNLI，并按 10% / 30% / 100% 训练量比较数据效率。固定种子 42，`--verify-repro` 可输出确定性复现检查。

## 目录结构

```
configs/default.yaml      # 路径、数据集、模型与训练超参
requirements.txt
run_all.py                # 统一入口
src/__init__.py           # 导入时补默认 HF_ENDPOINT
src/adapters.py           # QEvasion / QNLI 加载、字段对齐、分组划分与抽样
src/utils.py              # 配置、目录、日志、设备与指标工具
src/eda.py                # 标签与长度分布统计（table1、fig1、fig2）
src/baselines.py          # 多数类、TF-IDF + LR、Sentence-Transformer + LR
src/train_transformer.py  # RoBERTa 微调、混淆矩阵、预测与错误样本导出
src/transfer_and_efficiency.py  # QNLI 迁移与数据效率实验（table7、fig4、fig5）
results/                  # 指标、表格与预测
figures/                  # fig1 ~ fig5
logs/                     # 运行时生成，不入库
checkpoints/              # 运行时生成，不入库
```

## 安装

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

首次运行会从 Hugging Face 下载 `ailsntua/QEvasion`、`nyu-mll/glue`（qnli 子集）、`roberta-base` 与 `sentence-transformers/all-MiniLM-L6-v2`；未设置 `HF_ENDPOINT` 时默认使用 `https://hf-mirror.com`，缓存目录为 `data_cache/`。

## 运行

```bash
python run_all.py                                   # 全流程：EDA → 基线 → Transformer → 迁移 → 数据效率
python run_all.py --stage eda                       # 仅 EDA
python run_all.py --stage baselines                 # 仅基线
python run_all.py --stage transformer               # 基线 + RoBERTa 微调
python run_all.py --stage transfer                  # 基线 + RoBERTa + QNLI 迁移
python run_all.py --stage efficiency                # 基线 + QNLI 数据效率
python run_all.py --run-plain-ft                    # 额外跑无改进策略的普通微调对照
python run_all.py --qnli-full                       # 使用完整 QNLI 训练集（默认抽样 20000 条）
python run_all.py --qnli-pool-size 8000             # 自定义 QNLI 训练池大小
python run_all.py --model roberta-base --seed 42    # 覆盖模型名与随机种子
python run_all.py --config configs/default.yaml     # 指定配置文件
python run_all.py --verify-repro                    # 重跑基线并写入 results/repro_check.json
```

`--stage` 可选 `all`、`eda`、`baselines`、`transformer`、`transfer`、`efficiency`；`transformer`、`transfer`、`efficiency` 阶段会先自动运行基线以复用其编码器或指标。

## 输出

| 文件 | 说明 |
| --- | --- |
| `results/table1_data_stats.csv`、`results/dataset_stats.json` | QEvasion / QNLI 数据规模与划分统计 |
| `results/table3_overall.csv` | QEvasion 测试集准确率、宏平均 P / R / F1 与耗时 |
| `results/table4_per_class.csv` | QEvasion 各类别 precision / recall / F1 / support |
| `results/table7_transfer.csv` | QNLI 迁移结果（原任务直推、零样本映射、QNLI 微调等设置） |
| `results/data_efficiency.csv`、`results/data_efficiency.json` | QNLI 10% / 30% / 100% 训练量下的准确率与宏 F1 |
| `results/all_metrics.json` | 上述全部指标的汇总，含混淆矩阵 |
| `results/repro_check.json` | 同种子重跑的宏 F1 差值与 `deterministic_pass` |
| `results/predictions_*.csv`、`results/error_candidates.csv` | 各模型测试集预测与错误候选样本 |
| `results/tfidf_ablation.csv`、`results/tfidf_top_features.json` | TF-IDF 特征数消融与高权重特征 |
| `results/group_length_analysis.json` | 按回答组分桶的长度与性能分析 |
| `figures/fig1_label_distribution.png`、`figures/fig2_length_distribution.png` | 标签分布与长度分布 |
| `figures/fig3_confusion_matrix.png` | 各模型混淆矩阵 |
| `figures/fig4_transfer_comparison.png`、`figures/fig5_data_efficiency_curve.png` | 迁移设置对比与数据效率曲线 |

运行日志写入 `logs/run_all.log`，汇总文本写入 `logs/run_summary.txt`。
