# evaluate_hybrid_selector.py
import os
import logging
import pickle
import glob
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from beir import util, LoggingHandler
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from typing import List, Dict

# --- 基础设置 ---
logging.basicConfig(
    format='%(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
    handlers=[LoggingHandler()]
)
os.environ["CUDA_VISIBLE_DEVICES"] = "6"
torch.cuda.empty_cache()

# --- 配置区 ---
## 适配器权重文件
CHECKPOINT_PATH = "/home1/myb/te/distill-retriever/checkpoints_bert2qwen_opt_pca-domainfull/best_model.pt"
##文档编码器
LLM_MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
MAX_SEQ_LENGTH = 256
BATCH_SIZE = 4  # 可根据显存调整
##选择器权重文件
SELECTOR_PATH = "/home1/myb/te/distill-retriever/selector_output/final"

datasets_to_evaluate =  ["fiqa"]  # msmarco ,"webis-touche2020","nfcorpus","fiqa"
benchmark_base_path = "benchmarks/raw"
EMBEDDING_BASE_DIR = "./asym_embeddings/Qwen-4B"  # 已有 corpus embeddings 的根目录


# ===================== Bert2LLMMLP 模型定义 =====================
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


# ===================== Finetuned BERT+MLP Query Encoder =====================
class FinetunedBERTMLPQueryEncoder:
    def __init__(self, checkpoint_path: str, max_seq_length: int = 256, device: str = "cuda"):
        self.device = device
        self.max_seq_length = max_seq_length

        logging.info(f"Loading finetuned BERT+MLP checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        self.bert_model_name = ckpt["bert_model_name"]
        self.bert_dim = ckpt["bert_dim"]
        self.llm_dim = ckpt["llm_dim"]

        self.bert = SentenceTransformer(self.bert_model_name).to(device)
        self.bert.load_state_dict(ckpt["bert_state_dict"])
        self.bert.eval()

        self.mlp = Bert2LLMMLP(bert_dim=self.bert_dim, llm_dim=self.llm_dim, dropout=0.1).to(device)
        self.mlp.load_state_dict(ckpt["mlp_state_dict"])
        self.mlp.eval()

        self.query_prefix = "query: "
        self.output_dim = self.llm_dim

    def _get_bert_embeddings(self, sentences: List[str]) -> torch.Tensor:
        features = self.bert.tokenize(sentences)
        features = {k: v.to(self.device) for k, v in features.items()}
        with torch.no_grad():
            return self.bert(features)["sentence_embedding"]

    def encode_queries(self, queries: List[str], batch_size: int = 16, **kwargs) -> np.ndarray:
        prefixed_queries = [self.query_prefix + q.strip() for q in queries]
        all_embeddings = []
        for i in range(0, len(prefixed_queries), batch_size):
            batch = prefixed_queries[i:i + batch_size]
            with torch.no_grad():
                bert_emb = self._get_bert_embeddings(batch)
                mlp_emb = self.mlp(bert_emb)
                norm_emb = F.normalize(mlp_emb, p=2, dim=1)
                all_embeddings.append(norm_emb.cpu())
        return torch.cat(all_embeddings, dim=0).numpy()


# ===================== Selector 批量打标 =====================
def batch_classify_queries(queries: Dict[str, str], selector_path: str, batch_size: int = 64) -> Dict[str, bool]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Classifying queries using selector from {selector_path} on {device}")

    tokenizer = AutoTokenizer.from_pretrained(selector_path)
    model = AutoModelForSequenceClassification.from_pretrained(selector_path)
    classifier = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=0 if device == "cuda" else -1,
        batch_size=batch_size,
        return_all_scores=False
    )

    qids = list(queries.keys())
    texts = list(queries.values())
    predictions = classifier(texts)

    qid_to_is_hard = {}
    for qid, pred in zip(qids, predictions):
        qid_to_is_hard[qid] = (pred["label"] == "LABEL_1")

    num_hard = sum(qid_to_is_hard.values())
    logging.info(f"Hard queries: {num_hard}/{len(qids)} ({num_hard / len(qids):.2%})")
    return qid_to_is_hard


# ===================== Dummy Doc Encoder (仅用于 DRES 初始化) =====================
class DummyDocEncoder:
    def __init__(self):
        self.qry_prompt = None  # 不使用
        self.max_seq_length = MAX_SEQ_LENGTH


# ===================== 主评估函数 =====================
def evaluate_on_dataset(dataset_name: str, small_query_encoder, large_model_name, batch_size: int = 16):
    logging.info(f"\n{'='*60}")
    logging.info(f"Evaluating dataset: {dataset_name} (Hybrid Routing)")
    logging.info(f"{'='*60}")

    # Load data
    data_path = os.path.join(benchmark_base_path, dataset_name)
    if not os.path.exists(data_path):
        logging.info(f"Downloading {dataset_name}...")
        url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset_name}.zip"
        util.download_and_unzip(url, benchmark_base_path)
    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="test")

    # Step 1: Classify queries
    qid_to_is_hard = batch_classify_queries(queries, SELECTOR_PATH, batch_size=64)

    # Step 2: Split queries
    easy_queries = {qid: q for qid, q in queries.items() if not qid_to_is_hard[qid]}
    hard_queries = {qid: q for qid, q in queries.items() if qid_to_is_hard[qid]}
    logging.info(f"Easy: {len(easy_queries)}, Hard: {len(hard_queries)}")

    # Step 3: Encode easy queries (small model)
    all_query_embeddings = {}
    if easy_queries:
        logging.info("Encoding easy queries with Finetuned BERT+MLP...")
        easy_emb_array = small_query_encoder.encode_queries(
            list(easy_queries.values()), batch_size=batch_size
        ).astype(np.float32)
        all_query_embeddings.update({
            qid: easy_emb_array[i] for i, qid in enumerate(easy_queries.keys())
        })

    # Step 4: Encode hard queries (Qwen-4B)
    if hard_queries:
        logging.info("Encoding hard queries with Qwen-4B...")
        large_encoder = SentenceTransformer(large_model_name, device="cuda")
        large_encoder.max_seq_length = MAX_SEQ_LENGTH
        hard_texts = ["query: " + q.strip() for q in hard_queries.values()]
        hard_emb_array = large_encoder.encode(
            hard_texts,
            batch_size=batch_size,
            normalize_embeddings=True
        ).astype(np.float32)
        all_query_embeddings.update({
            qid: hard_emb_array[i] for i, qid in enumerate(hard_queries.keys())
        })

    # Step 5: Save hybrid queries.pkl in BEIR tuple format: (embeddings, qids)
    output_dir = os.path.join(EMBEDDING_BASE_DIR, dataset_name)
    os.makedirs(output_dir, exist_ok=True)
    query_pkl_path = os.path.join(output_dir, "hybrid_queries.pkl")

    # Sort qids to ensure deterministic order (e.g., same as original queries dict keys)
    qids_sorted = list(queries.keys())  # preserve original order
    emb_list = [all_query_embeddings[qid] for qid in qids_sorted]
    emb_array = np.stack(emb_list)  # [N, 2560]

    with open(query_pkl_path, 'wb') as f:
        pickle.dump((emb_array, qids_sorted), f)
    logging.info(f"✅ Saved hybrid queries.pkl (tuple format) to {query_pkl_path}")

    # Step 6: Load corpus embedding files
    doc_emb_files = sorted(glob.glob(os.path.join(output_dir, "corpus.*.pkl")))
    if not doc_emb_files:
        raise FileNotFoundError(f"No corpus embeddings found in {output_dir}. Please encode corpus first.")

    # Step 7: Retrieve using BEIR official method
    dummy_doc_encoder = DummyDocEncoder()
    retriever = DRES(dummy_doc_encoder, batch_size=batch_size)
    results = retriever.search_from_files(
        query_embeddings_file=query_pkl_path,
        corpus_embeddings_files=doc_emb_files,
        top_k=1000,
        score_function="dot"
    )

    # Step 8: Evaluate
    evaluator = EvaluateRetrieval()
    ndcg, _map, recall, precision = evaluator.evaluate(qrels, results, [10, 100])

    routing_rate = len(hard_queries) / len(queries)
    return {
        "Dataset": dataset_name,
        "NDCG@10": round(ndcg["NDCG@10"], 5),
        "NDCG@100": round(ndcg["NDCG@100"], 5),
        "Recall@10": round(recall["Recall@10"], 5),
        "Recall@100": round(recall["Recall@100"], 5),
        "Large_Routing_Rate": round(routing_rate, 4)
    }


# ===================== Main =====================
if __name__ == "__main__":
    # Initialize small query encoder
    small_query_encoder = FinetunedBERTMLPQueryEncoder(
        checkpoint_path=CHECKPOINT_PATH,
        max_seq_length=MAX_SEQ_LENGTH,
        device="cuda"
    )

    # Evaluate each dataset
    all_results = []
    for dataset in datasets_to_evaluate:
        try:
            result = evaluate_on_dataset(
                dataset_name=dataset,
                small_query_encoder=small_query_encoder,
                large_model_name=LLM_MODEL_NAME,
                batch_size=BATCH_SIZE
            )
            all_results.append(result)
            logging.info(f"\n✅ {dataset} done: {result}")
        except Exception as e:
            logging.error(f"❌ Failed on {dataset}: {e}")
            continue

    # Save and print results
    result_df = pd.DataFrame(all_results)
    output_csv = "./hybrid_selector_evaluation_results.csv"
    result_df.to_csv(output_csv, index=False)
    logging.info(f"\n🎉 All evaluations completed! Results saved to {output_csv}")
    print("\n" + "="*90)
    print(result_df.to_string(index=False))