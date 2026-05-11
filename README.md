# 基于动态选择的非对称检索框架

将大型 LLM 嵌入模型（Qwen-4B）的检索能力蒸馏到轻量级 BERT 模型，并通过智能查询路由在精度与速度之间取得平衡。

## 核心思路

- **知识蒸馏**：训练 MLP 适配器，将 BERT嵌入映射到 Qwen3-embedding空间
- **动态路由**：训练查询难度分类器，简单查询走 BERT+MLP，复杂查询走 Qwen-4B
- **目标**：在 BEIR 基准上保持检索精度，同时大幅降低推理延迟

## 文件说明

| 文件 | 作用 |
|------|------|
| `bert-llm.py` | 训练 BERT→Qwen 的 MLP 适配器（PCA 降维 + 余弦损失） |
| `train_data_cos.py` | 准备训练数据：加载 BEIR 数据集、LLM 查询改写增强、生成 Qwen 嵌入 |
| `generate.py` | 计算 BERT+MLP 与 Qwen-4B 的余弦相似度，为选择器生成标签 |
| `selector_train.py` | 基于相似度阈值训练二分类器（easy/hard 查询判断） |
| `eval_selector_hybrid.py` | 在 BEIR 基准上评估混合路由系统（NDCG、Recall 等指标） |
| `speed.py` | 测试端到端推理延迟，统计大模型实际调用比例 |
| `dis.yaml` | 该项目的依赖环境 |

## 使用流程

```bash
# 1. 准备训练数据
python train_data_cos.py

# 2. 计算相似度标签
python generate.py

# 3. 训练 MLP 适配器
python bert-llm.py

# 4. 训练查询选择器
python selector_train.py

# 5. 评估混合系统
python eval_selector_hybrid.py

# 6. 测试推理速度
python speed.py
```

## 模型与数据集

- **教师模型**：Qwen-4B（2560 维嵌入）
- **学生模型**：BERT（384 维）+ MLP 适配器
- **选择器**：轻量级二分类器
- **评测数据集**：Touche、FIQA、NFCorpus、SciFact、Covid等 BEIR 基准
