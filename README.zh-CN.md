# 稻米品种分类与模型卡

[English](README.md)  ·  [作品集中的本项目](https://hangyi-data-portfolio.foggycinch32.chatgpt.site/#p3)

## 分类更准，是否意味着概率更可靠？

以 3,810 条稻米形态记录为样本，在训练集内用五折交叉验证比较四种模型。逻辑回归的平均 Macro F1 最高（**0.9256**）。随后进行概率校准，并用 SHAP 解释特征贡献。

留出集上，准确率从 94.36% 升至 **94.49%**，但 Brier 分数从 0.05080 升至 0.05090（越低越好）。这次校准没有改善该项概率误差。下图展示的是训练期选型，不是测试分数。

![四种模型的交叉验证分数](assets/results.png)

[质量检查](src/rice_model_card/data.py) · [选型与校准](src/rice_model_card/modeling.py) · [Streamlit](app.py) · [测试](tests/)

本次运行的图表来源（运行后在本地生成）：`results/cv_model_comparison.csv` · `results/test_calibration_comparison.csv`

## 数据来源

数据来自 [UCI Rice (Cammeo and Osmancik)](https://archive.ics.uci.edu/dataset/545/rice%2Bcammeo%2Band%2Bosmancik)，共 3,810 条记录、7 个数值特征和 1 个二分类标签，许可证为 CC BY 4.0。下载器会在 `data/raw/source_manifest.json` 中记录数据 URL、访问日期与 SHA-256 哈希。

原始数据、处理数据、结果、模型和压缩包均被 `.gitignore` 排除，不会进入 Git 提交。

## 分析流程

1. 检查字段、样本数、缺失值、重复记录、数值范围、类别分布和 IQR 异常值。
2. 固定 80/20 分层训练/测试切分。
3. 仅在训练集上使用 5 折 Stratified CV 调整 Logistic Regression、KNN、Random Forest、Histogram Gradient Boosting。
4. 按 Macro F1 选定模型，在训练集内交叉校准概率，随后只评估一次锁定测试集。
5. 输出 Macro F1、accuracy、ROC-AUC、PR-AUC、Brier score、log loss、校准曲线、SHAP 解释和英文模型卡。

## 本地运行

建议使用 Python 3.11 或 3.12，在本仓库根目录下使用独立虚拟环境。首次获取数据需要联网。

```powershell
python -m pip install -e ".[dev]"
python -m rice_model_card.pipeline
python -m streamlit run app.py
```

如自动下载失败，请从 UCI 页面下载压缩包，命名为 `rice_cammeo_osmancik.zip` 并放入 `data/raw/`，再执行：

```powershell
python -m rice_model_card.pipeline --skip-download
```

测试命令：`python -m pytest`。

## 课程关联与使用边界

本项目基于在校作业的研究主题和分析顺序进行独立复刻，但不包含悉尼大学课程材料、课程题目、已提交作业、组员成果、原始代码、报告、Notebook 或任何个人身份信息。

项目仅用于解释性求职展示，不构成稻米质量认证、农业生产建议、因果推断或实验室检测的替代方案。
