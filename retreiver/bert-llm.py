# ===================== 基础配置（补充缺失项、修复配置） =====================
import os
import json
import argparse
import pathlib
import logging
from typing import List, Tuple, Optional
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.decomposition import PCA

from sentence_transformers import SentenceTransformer
from transformers import logging as hf_logging

hf_logging.set_verbosity_error()

import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.nn.functional as F

from sentence_transformers import SentenceTransformer, LoggingHandler

# 补充核心缺失配置
QUERY_PREFIX = "query: "
SEED = 42

# 环境配置
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.cuda.empty_cache()

# 固定随机种子
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# 路径配置
DIR_THIS = pathlib.Path(__file__).resolve().parent
DIR_LLM_EMBEDS = DIR_THIS / "llm_embeddings_qwen-4B-domain"
DIR_CHECKPOINT = DIR_THIS / "checkpoints_bert2qwen_opt_pca-domainfull"
DIR_CHECKPOINT.mkdir(exist_ok=True, parents=True)

# 日志配置
logging.basicConfig(
    format='%(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
    handlers=[LoggingHandler()],
)


# ===================== 优化版 Scaled Cosine Loss（避免训练震荡） =====================
def scaled_cosine_loss(pred: torch.Tensor, target: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    # L2归一化（保障余弦相似度有效性）
    pred_norm = F.normalize(pred, p=2, dim=1)
    target_norm = F.normalize(target, p=2, dim=1)

    # 计算余弦相似度
    sim = torch.sum(pred_norm * target_norm, dim=1)

    # 损失计算：最大化相似度 → 最小化(1 - sim)/temperature，约束损失非负
    loss = (1 - sim) / temperature

    return loss.mean()


# ===================== Query Identity Accuracy@1（保持不变） =====================
def compute_query_identity_acc(mapped_list: List[torch.Tensor], target_list: List[torch.Tensor]) -> float:
    if not mapped_list:
        return 0.0
    mapped = torch.cat(mapped_list, dim=0)
    target = torch.cat(target_list, dim=0)
    sims = mapped @ target.t()
    correct = (sims.argmax(dim=1) == torch.arange(sims.size(0), device=sims.device)).sum().item()
    return correct / sims.size(0)


# ===================== 数据集类：支持原始 + PCA 版本（保持不变） =====================
class AlignDataset(Dataset):
    def __init__(
            self,
            queries: List[str],
            llm_embeddings_orig: torch.Tensor,
            llm_embeddings_pca: Optional[torch.Tensor] = None
    ):
        self.queries = queries
        self.llm_embeddings_orig = llm_embeddings_orig  # [N, 2560] — 原始Qwen嵌入（用于推理兼容性）
        self.llm_embeddings_pca = llm_embeddings_pca  # [N, D_pca] — PCA投影后嵌入（用于计算损失）

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, idx: int) -> Tuple[str, torch.Tensor, Optional[torch.Tensor]]:
        orig = self.llm_embeddings_orig[idx]
        pca = self.llm_embeddings_pca[idx] if self.llm_embeddings_pca is not None else None
        return self.queries[idx], orig, pca


# ===================== 改进版 MLP（保持不变） =====================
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


# ===================== PCA可导投影层（核心新增：保障梯度传播） =====================
class PCAProjection(nn.Module):

    def __init__(self, pca_model: PCA):
        super().__init__()
        # 提取PCA核心参数并转换为PyTorch参数（无需更新，设置requires_grad=False）
        self.pca_components = torch.from_numpy(pca_model.components_).float()  # [D_pca, 2560]
        self.pca_mean = torch.from_numpy(pca_model.mean_).float()  # [2560]

        # 封装为nn.Parameter，支持设备迁移（CPU → CUDA）
        self.pca_components = nn.Parameter(self.pca_components, requires_grad=False)
        self.pca_mean = nn.Parameter(self.pca_mean, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 步骤1：去均值（与Scikit-learn PCA逻辑一致）
        x_centered = x - self.pca_mean.to(x.device)

        # 步骤2：矩阵乘法实现投影（等价于pca_model.transform()）
        x_pca = torch.matmul(x_centered, self.pca_components.t().to(x.device))

        return x_pca


# ===================== 获取可导 BERT 嵌入（保持不变） =====================
def get_bert_embeddings(model: SentenceTransformer, sentences: List[str]) -> torch.Tensor:
    model.eval()
    features = model.tokenize(sentences)
    for key in features:
        features[key] = features[key].to(model.device)
    with torch.set_grad_enabled(True):
        embeddings = model(features)['sentence_embedding']
    return embeddings




def load_llm_embeddings_from_dataset(dataset_dir: pathlib.Path, split: str) -> Tuple[torch.Tensor, List[str], int]:
    """从 dataset_dir/{split} 文件中加载嵌入、查询和维度"""
    embed_path = dataset_dir / f"qwen_embeddings_{split}.pt"
    text_path = dataset_dir / f"queries_{split}.txt"
    meta_path = dataset_dir / f"qwen_embeddings_{split}_meta.json"

    if not (embed_path.exists() and text_path.exists() and meta_path.exists()):
        raise FileNotFoundError(f"Missing files in {dataset_dir} for split '{split}'")

    embeddings = torch.load(embed_path, map_location="cpu")
    with open(text_path, "r", encoding="utf-8") as f:
        queries = [line.strip() for line in f if line.strip()]
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    llm_dim = meta["embed_dim"]

    assert embeddings.size(0) == len(queries), f"Embedding/text count mismatch in {dataset_dir}/{split}"
    return embeddings, queries, llm_dim


# ===================== 替换：加载全部训练数据并拟合PCA（支持多数据集） =====================
def load_all_train_data_and_fit_pca(
    base_dir: pathlib.Path,
    pca_n_components: int = 1024
) -> Tuple[torch.Tensor, torch.Tensor, List[str], int, PCA]:

    all_orig, all_queries = [], []
    llm_dim = None

    # 获取所有数据集目录
    dataset_dirs = [d for d in base_dir.iterdir() if d.is_dir()]
    if not dataset_dirs:
        raise RuntimeError(f"No dataset directories found in {base_dir}")

    logging.info(f"Loading train data from {len(dataset_dirs)} datasets: {[d.name for d in dataset_dirs]}")

    for d in dataset_dirs:
        try:
            orig, queries, dim = load_llm_embeddings_from_dataset(d, "train")
            if llm_dim is None:
                llm_dim = dim
            else:
                assert llm_dim == dim, f"Dimension mismatch in {d.name}: expected {llm_dim}, got {dim}"
            all_orig.append(orig)
            all_queries.extend(queries)
            logging.info(f"  - Loaded {d.name}: {len(queries)} train samples")
        except Exception as e:
            logging.warning(f"  ⚠️ Skipping {d.name}: {e}")
            continue

    if not all_orig:
        raise RuntimeError("No valid training data loaded from any dataset!")

    # 合并
    train_orig = torch.cat(all_orig, dim=0)
    logging.info(f"✅ Total training samples: {len(all_queries)}")

    # 拟合 PCA
    logging.info(f"Fitting PCA (n_components={pca_n_components}) on combined train set...")
    pca = PCA(n_components=pca_n_components, random_state=SEED)
    train_pca_np = pca.fit_transform(train_orig.float().numpy())
    train_pca = torch.from_numpy(train_pca_np).float()

    return train_orig, train_pca, all_queries, llm_dim, pca


# ===================== 替换：加载验证集（从指定数据集，如 msmarco） =====================
def load_valid_data_with_fitted_pca(
    base_dir: pathlib.Path,
    dataset_name: str,
    pca_model: PCA
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """从 base_dir/dataset_name 加载 valid 嵌入，并用已拟合的 PCA 转换"""
    dataset_dir = base_dir / dataset_name
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Validation dataset directory not found: {dataset_dir}")

    valid_orig, valid_queries, _ = load_llm_embeddings_from_dataset(dataset_dir, "valid")
    logging.info(f"Applying pre-fitted PCA to {dataset_name}/valid ({len(valid_queries)} samples)...")
    valid_pca_np = pca_model.transform(valid_orig.float().numpy())
    valid_pca = torch.from_numpy(valid_pca_np).float()
    return valid_orig, valid_pca, valid_queries




# ===================== 训练函数（集成PCA，修复梯度传播问题） =====================
def train(
        bert_model_name: str = "msmarco-bert-base-dot-v5",
        batch_size: int = 64,
        epochs: int = 10,
        lr: float = 3e-4,
        bert_lr: float = 1e-5,
        weight_decay: float = 1e-4,
        patience: int = 3,
        temperature: float = 0.07,
        pca_n_components: int = 1024,
        valid_dataset: str = "scifact"  # 新增参数：指定验证集
):
    logging.info("=" * 50)
    logging.info("Starting JOINT training on ALL datasets with BERT+MLP+PCA alignment")
    logging.info("=" * 50)

    # Step 1: 加载所有训练集并拟合 PCA
    train_orig, train_pca, train_queries, llm_dim, pca_model = load_all_train_data_and_fit_pca(
        DIR_LLM_EMBEDS, pca_n_components=pca_n_components
    )

    # Step 2: 加载验证集（从指定数据集，复用训练 PCA）
    valid_orig, valid_pca, valid_queries = load_valid_data_with_fitted_pca(
        DIR_LLM_EMBEDS, dataset_name=valid_dataset, pca_model=pca_model
    )

    # Step 3：初始化模型和可导PCA层
    logging.info(f"Loading BERT model: {bert_model_name}")
    bert_model = SentenceTransformer(bert_model_name).to("cuda")
    bert_model.train()
    bert_dim = bert_model.get_sentence_embedding_dimension()
    logging.info(f"Model Dim Info — BERT: {bert_dim}, LLM orig: {llm_dim}, PCA: {pca_n_components}")

    # 初始化MLP和PCA可导投影层
    mlp = Bert2LLMMLP(bert_dim=bert_dim, llm_dim=llm_dim, dropout=0.1).to("cuda")
    pca_projection = PCAProjection(pca_model).to("cuda")  # 核心新增：保障梯度传播
    logging.info(f"✅ Initialized MLP: {bert_dim} → 2048 → 4096 → {llm_dim}")
    logging.info(f"✅ Initialized PCA projection layer (2560 → {pca_n_components})")

    # Step 4：初始化数据集和DataLoader
    train_dataset = AlignDataset(train_queries, train_orig, train_pca)
    valid_dataset = AlignDataset(valid_queries, valid_orig, valid_pca)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    # Step 5：初始化优化器和学习率调度器
    optimizer = optim.AdamW([
        {'params': bert_model.parameters(), 'lr': bert_lr},
        {'params': mlp.parameters(), 'lr': lr}
    ], weight_decay=weight_decay)

    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # Step 6：训练参数初始化
    best_val_acc1 = -1.0
    early_stop_cnt = 0

    # Step 7：开始训练循环
    for epoch in range(epochs):
        # ========== 训练阶段 ==========
        bert_model.train()
        mlp.train()
        pca_projection.train()  # 虽无需更新参数，保持模式一致
        total_train_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]")

        for batch_queries, _, batch_llm_pca in train_bar:
            # 设备迁移
            batch_llm_pca = batch_llm_pca.to("cuda", dtype=torch.float32)
            # 构造带前缀的查询文本
            prefixed_queries = [QUERY_PREFIX + q for q in batch_queries]

            # 获取BERT嵌入 + MLP映射 + PCA投影（全链路带梯度）
            bert_embeds = get_bert_embeddings(bert_model, prefixed_queries)
            mapped_full = mlp(bert_embeds)  # [B, 2560]
            mapped_pca = pca_projection(mapped_full)  # [B, D_pca]（可导，核心修正）

            # 计算损失
            loss = scaled_cosine_loss(mapped_pca, batch_llm_pca, temperature=temperature)

            # 反向传播与参数更新
            optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪，提升训练稳定性
            torch.nn.utils.clip_grad_norm_(
                parameters=list(bert_model.parameters()) + list(mlp.parameters()),
                max_norm=1.0
            )
            optimizer.step()

            # 累计损失
            total_train_loss += loss.item() * len(batch_queries)
            train_bar.set_postfix({"loss": f"{loss.item():.6f}"})

        # 计算平均训练损失
        avg_train_loss = total_train_loss / len(train_dataset)

        # ========== 验证阶段 ==========
        bert_model.eval()
        mlp.eval()
        pca_projection.eval()
        total_val_loss = 0.0
        val_mapped_pca_list, val_target_pca_list = [], []
        val_bar = tqdm(valid_loader, desc=f"Epoch {epoch + 1}/{epochs} [Valid]")

        with torch.no_grad():
            for batch_queries, _, batch_llm_pca in val_bar:
                # 设备迁移
                batch_llm_pca = batch_llm_pca.to("cuda", dtype=torch.float32)
                # 构造带前缀的查询文本
                prefixed_queries = [QUERY_PREFIX + q for q in batch_queries]

                # 获取BERT嵌入 + MLP映射 + PCA投影
                bert_embeds = get_bert_embeddings(bert_model, prefixed_queries)
                mapped_full = mlp(bert_embeds)
                mapped_pca = pca_projection(mapped_full)

                # 计算损失
                loss = scaled_cosine_loss(mapped_pca, batch_llm_pca, temperature=temperature)
                total_val_loss += loss.item() * len(batch_queries)

                # 收集数据用于计算Acc@1
                val_mapped_pca_list.append(F.normalize(mapped_pca, dim=1).cpu())
                val_target_pca_list.append(F.normalize(batch_llm_pca, dim=1).cpu())
                val_bar.set_postfix({"val_loss": f"{loss.item():.6f}"})

        # 计算验证集指标
        avg_val_loss = total_val_loss / len(valid_dataset)
        val_acc1 = compute_query_identity_acc(val_mapped_pca_list, val_target_pca_list)
        scheduler.step()

        # 打印日志
        logging.info(
            f"Epoch {epoch + 1} | Train Loss: {avg_train_loss:.6f} | "
            f"Valid Loss: {avg_val_loss:.6f} | Valid Acc@1: {val_acc1:.4f}"
        )

        # 早停与最佳模型保存
        if val_acc1 > best_val_acc1:
            best_val_acc1 = val_acc1
            early_stop_cnt = 0
            # 保存完整模型参数（含PCA核心参数）
            torch.save({
                "bert_state_dict": bert_model.state_dict(),
                "mlp_state_dict": mlp.state_dict(),
                "pca_components": torch.from_numpy(pca_model.components_).float(),
                "pca_mean": torch.from_numpy(pca_model.mean_).float(),
                "pca_explained_variance": torch.from_numpy(pca_model.explained_variance_).float(),
                "pca_explained_variance_ratio": torch.from_numpy(pca_model.explained_variance_ratio_).float(),
                "bert_dim": bert_dim,
                "llm_dim": llm_dim,
                "pca_n_components": pca_n_components,
                "epoch": epoch + 1,
                "best_val_acc1": best_val_acc1,
                "bert_model_name": bert_model_name,
                "temperature": temperature
            }, DIR_CHECKPOINT / "best_model.pt")
            logging.info(f"✅ Best model saved (Acc@1: {val_acc1:.4f})")
        else:
            early_stop_cnt += 1
            if early_stop_cnt >= patience:
                logging.info(f"🛑 Early stopping after {patience} epochs without improvement")
                break

    # 保存最终模型
    torch.save({
        "bert_state_dict": bert_model.state_dict(),
        "mlp_state_dict": mlp.state_dict(),
        "pca_components": torch.from_numpy(pca_model.components_).float(),
        "pca_mean": torch.from_numpy(pca_model.mean_).float(),
        "bert_dim": bert_dim,
        "llm_dim": llm_dim,
        "pca_n_components": pca_n_components,
        "final_val_acc1": val_acc1,
        "bert_model_name": bert_model_name
    }, DIR_CHECKPOINT / "final_model.pt")

    logging.info("🎉 Training completed! Checkpoints saved to: " + str(DIR_CHECKPOINT))


# ===================== 主函数 =====================
def main(args):
    train(
        bert_model_name=args.bert_model,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        bert_lr=args.bert_lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        temperature=args.temperature,
        pca_n_components=args.pca_n_components,
        valid_dataset = "msmarco"  # 👈 指定验证集
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BERT+MLP → Qwen alignment with PCA (Fixed Version)")
    parser.add_argument("--bert_model", type=str, default="msmarco-bert-base-dot-v5")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4, help="MLP learning rate")
    parser.add_argument("--bert_lr", type=float, default=1e-5, help="BERT fine-tuning learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--pca_n_components", type=int, default=1024, help="PCA dimensionality")
    parser.add_argument("--valid_dataset", type=str, default="msmarco",
                        help="Dataset name for validation (e.g., msmarco, fiqa)")

    args = parser.parse_args()
    main(args)