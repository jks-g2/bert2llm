import os
import speed
import torch
import logging
import pickle
import numpy as np
import pandas as pd
from typing import List, Dict
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from beir.datasets.data_loader import GenericDataLoader
from beir import util

# --- 基础配置 (根据你的环境修改) ---
# 适配器权重文件
CHECKPOINT_PATH = "/home1/myb/te/distill-retriever/checkpoints_bert2qwen_opt_pca-domainfull/best_model.pt"
#文档编码器
LLM_MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
#选择器权重文件
SELECTOR_PATH = "/home1/myb/te/distill-retriever/selector_output/final"
#向量存储路径
BENCHMARK_BASE_PATH = "benchmarks/raw"
#测评数据集
DATASETS = ["scifact", "nfcorpus", "fiqa","trec-covid","webis-touche2020"]  # 你要测试的数据集列表
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 配置日志
logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)


# ===================== 模型类定义 =====================
class Bert2LLMMLP(nn.Module):
    def __init__(self, bert_dim: int, llm_dim: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(bert_dim, 2560),
            nn.LayerNorm(2560),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2560, 2560),
            nn.LayerNorm(2560),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2560, llm_dim)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class HybridTimer:
    def __init__(self):
        logging.info(f"正在初始化模型到 {DEVICE}...")
        # 1. Selector
        self.selector_tokenizer = AutoTokenizer.from_pretrained(SELECTOR_PATH)
        self.selector_model = AutoModelForSequenceClassification.from_pretrained(SELECTOR_PATH).to(DEVICE)

        # 2. Small Model (BERT + MLP)
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        self.bert = SentenceTransformer(ckpt["bert_model_name"]).to(DEVICE)
        self.mlp = Bert2LLMMLP(ckpt["bert_dim"], ckpt["llm_dim"]).to(DEVICE)
        self.mlp.load_state_dict(ckpt["mlp_state_dict"])

        # 3. Large Model
        self.large_model = SentenceTransformer(
            LLM_MODEL_NAME,
            device=DEVICE,
            model_kwargs={"torch_dtype": torch.float32}  # 显式全精度
        )

        self.bert.eval()
        self.mlp.eval()
        self.selector_model.eval()

    @torch.no_grad()
    def process_and_time(self, queries: Dict[str, str]):
        latencies = []
        q_items = list(queries.items())

        logging.info(f"开始处理 {len(q_items)} 条查询...")
        for qid, text in q_items:
            # --- 步骤 1: Selector 耗时 ---
            start_sel = time.perf_counter()
            inputs = self.selector_tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
            is_hard = torch.argmax(self.selector_model(**inputs).logits, dim=-1).item() == 1
            t_sel = (time.perf_counter() - start_sel) * 1000

            # --- 步骤 2: 模型推理耗时 ---
            start_model = time.perf_counter()
            if is_hard:
                _ = self.large_model.encode(["query: " + text], normalize_embeddings=True)
                m_type = "Large"
            else:
                emb = self.bert.encode([text], convert_to_tensor=True)
                _ = F.normalize(self.mlp(emb), p=2, dim=1)
                m_type = "Small"
            t_model = (time.perf_counter() - start_model) * 1000

            latencies.append({
                "qid": qid,
                "type": m_type,
                "selector_ms": t_sel,
                "model_ms": t_model,
                "total_ms": t_sel + t_model
            })

        return pd.DataFrame(latencies)


# ===================== 主运行逻辑 =====================
def run_eval():
    timer = HybridTimer()
    summary_results = []

    for ds in DATASETS:
        # 下载/加载数据
        data_path = os.path.join(BENCHMARK_BASE_PATH, ds)
        if not os.path.exists(data_path):
            logging.info(f"下载数据集: {ds}")
            util.download_and_unzip(f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{ds}.zip",
                                    BENCHMARK_BASE_PATH)

        _, queries, _ = GenericDataLoader(data_folder=data_path).load(split="test")

        # 预热 GPU
        timer.process_and_time({"warmup": "test query"})

        # 正式计时
        df = timer.process_and_time(queries)

        # 统计
        hard_rate = (df['type'] == 'Large').mean()
        avg_sel = df['selector_ms'].mean()
        avg_small = df[df['type'] == 'Small']['model_ms'].mean()
        avg_large = df[df['type'] == 'Large']['model_ms'].mean()
        avg_total = df['total_ms'].mean()

        summary_results.append({
            "Dataset": ds,
            "Queries": len(df),
            "Hard_Rate": f"{hard_rate:.2%}",
            "Avg_Selector_ms": round(avg_sel, 2),
            "Avg_Small_ms": round(avg_small, 2),
            "Avg_Large_ms": round(avg_large, 2),
            "Avg_Total_ms": round(avg_total, 2)
        })

    # 输出表格
    final_df = pd.DataFrame(summary_results)
    print("\n" + "=" * 90)
    print("                     数据查询处理时间统计报告")
    print("=" * 90)
    print(final_df.to_string(index=False))
    final_df.to_csv("latency_report.csv", index=False)


if __name__ == "__main__":
    run_eval()