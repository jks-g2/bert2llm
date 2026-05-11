

import os
import json
import argparse
import pathlib
from typing import List
from typing import List, Tuple, Optional
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
os.environ["CUDA_VISIBLE_DEVICES"] = "6"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# ==================== 配置 ====================
QUERY_PREFIX = "query: "
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DIR_THIS = pathlib.Path(__file__).resolve().parent
LLM_EMBEDS_DIR = DIR_THIS / "llm_embeddings_qwen-4B-domain"
# 模型路径
QWEN06B_CKPT = DIR_THIS / "checkpoints_0.6_to_4B_cosine-new-lora" / "best_model.pt"
BERT_MLP_CKPT = DIR_THIS / "checkpoints_bert2qwen_opt_pca-domainfull" / "best_model.pt"  # ← 请替换为你的实际路径！

OUTPUT_JSON = DIR_THIS / "all_queries_two_models_cos_sim2.json"


# ==================== MLP for Qwen0.6B ====================
class StudentToTeacherMLP(torch.nn.Module):
    def __init__(self, student_dim: int, teacher_dim: int = 2560, dropout: float = 0.1):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(student_dim, 2560),
            torch.nn.LayerNorm(2560),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(2560, teacher_dim),
            torch.nn.LayerNorm(teacher_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(teacher_dim, teacher_dim)
        )

    def forward(self, x):
        return self.layers(x)


# ==================== MLP for BERT ====================
class Bert2LLMMLP(torch.nn.Module):
    def __init__(self, bert_dim: int, llm_dim: int, dropout: float = 0.1):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(bert_dim, 2560),
            torch.nn.LayerNorm(2560),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(2560, 2560),
            torch.nn.LayerNorm(2560),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(2560, llm_dim)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                torch.nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, torch.nn.LayerNorm):
                torch.nn.init.constant_(m.weight, 1.0)
                torch.nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)




from peft import LoraConfig, get_peft_model, TaskType




# ==================== 加载 BERT + MLP ====================
def load_bert_mlp(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_name = ckpt["bert_model_name"]
    bert_dim = ckpt["bert_dim"]

    model = SentenceTransformer(model_name).to(device)
    model.load_state_dict(ckpt["bert_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    mlp = Bert2LLMMLP(bert_dim=bert_dim, llm_dim=2560).to(device)
    mlp.load_state_dict(ckpt["mlp_state_dict"])
    mlp.eval()
    return model, mlp


# ==================== 加载教师模型 ====================
def load_teacher(device):
    return SentenceTransformer("Qwen/Qwen3-Embedding-4B").to(device).eval()




def collect_all_queries(base_dir: pathlib.Path, dataset_name: Optional[str] = None) -> List[str]:
    all_queries = []

    # 🔧 如果指定了 dataset_name，只遍历该目录
    if dataset_name:
        dirs_to_process = [base_dir / dataset_name]
        if not dirs_to_process[0].exists():
            raise FileNotFoundError(f"Dataset not found: {dirs_to_process[0]}")
    else:
        # 否则遍历所有子目录（原逻辑）
        dirs_to_process = [d for d in sorted(base_dir.iterdir()) if d.is_dir()]

    for d in dirs_to_process:
        if not d.is_dir():
            continue
        for split in ["train", "valid"]:
            f = d / f"queries_{split}.txt"
            if f.exists():
                with open(f, "r", encoding="utf-8") as fp:
                    qs = [line.strip() for line in fp if line.strip()]
                all_queries.extend(qs)

    return all_queries


# ==================== 主函数 ====================
def main(args):
    print("🔍 Loading models...")
    qwen_model, qwen_mlp = load_qwen06b_mlp(QWEN06B_CKPT, DEVICE)
    bert_model, bert_mlp = load_bert_mlp(BERT_MLP_CKPT, DEVICE)
    teacher = load_teacher(DEVICE)

    print("📥 Collecting all queries...")
    queries = collect_all_queries(LLM_EMBEDS_DIR,dataset_name="msmarco")
    print(f"✅ Total queries: {len(queries)}")

    results = []
    batch_size = args.batch_size

    for i in tqdm(range(0, len(queries), batch_size), desc="Processing"):
        batch_q = queries[i:i + batch_size]
        prefixed = [QUERY_PREFIX + q for q in batch_q]

        with torch.no_grad():
            # === Qwen0.6B + MLP ===

            # === BERT + MLP ===
            emb_bert = bert_model.encode(prefixed, convert_to_tensor=True, device=DEVICE)
            mapped_bert = bert_mlp(emb_bert)
            norm_bert = F.normalize(mapped_bert, dim=1)

            # === Teacher ===
            emb_teacher = teacher.encode(prefixed, convert_to_tensor=True, device=DEVICE)
            norm_teacher = F.normalize(emb_teacher, dim=1)

            # Cosine similarities
            cos_bert = torch.sum(norm_bert * norm_teacher, dim=1)

        # Save
        for j, q in enumerate(batch_q):
            results.append({
                "query": q,
                "cos_sim_bert_mlp": round(cos_bert[j].item(), 6)
            })

    # Save JSON
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    avg_bert = sum(r["cos_sim_bert_mlp"] for r in results) / len(results)

    print(f"\n🎉 Done! Saved to {args.output}")
    print(f"📊 Avg Cos Sim - BERT+MLP:    {avg_bert:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(OUTPUT_JSON))
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    # 🔴 重要：请确认 BERT checkpoint 路径正确！
    if not BERT_MLP_CKPT.exists():
        raise FileNotFoundError(f"BERT checkpoint not found: {BERT_MLP_CKPT}")

    main(args)
