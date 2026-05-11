import os
import json
import tarfile
import pathlib
import logging
from typing import Tuple, List, Dict, Union
from logging import StreamHandler, LogRecord
import torch
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForCausalLM
import gc

# 自定义日志处理器
class LoggingHandler(StreamHandler):
    def emit(self, record: LogRecord) -> None:
        super().emit(record)


# GPU 和环境配置
os.environ["CUDA_VISIBLE_DEVICES"] = "5"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.cuda.empty_cache()

# ===================== 路径配置（请修改本地数据集根目录） =====================
DIR_THIS = pathlib.Path(__file__).resolve().parent
DIR_DOWN = DIR_THIS / "downloads"
DIR_LLM_EMBEDS = DIR_THIS / "llm_embeddings_qwen-4B-domain-new"
DIR_LLM_EMBEDS.mkdir(exist_ok=True, parents=True)

# 本地 BEIR 数据集根目录（修改为你的实际路径！）
LOCAL_BEIR_ROOT = pathlib.Path("/home1/myb/te/distill-retriever/benchmarks/raw")
DATASETS_TO_AUGMENT = {"fiqa", "nfcorpus", "scifact", "hotpotqa"}  # ← 精确匹配你的需求
AUG_PER_QUERY = 1
# 数据集配置
# - msmarco: 保留原有 TSV 逻辑
# - fiqa/nfcorpus/scifact: 本地 JSONL+TSV 混合格式
DATASET_CONFIGS = {
    "msmarco": {
        "type": "original_tsv",
        "tar_name": "queries.tar.gz",
        "train_file": "queries.train.tsv",
        "valid_file": "queries.eval.tsv",
        "url": "https://msmarco.z22.web.core.windows.net/msmarcoranking/queries.tar.gz"
    },
    "fiqa": {
        "type": "beir_jsonl_tsv",
        "local_dir": LOCAL_BEIR_ROOT / "fiqa",
        "queries_jsonl": "queries.jsonl",  # 主查询文件
        "train_tsv": "train.tsv",  # 训练集拆分 TSV
        "valid_tsv": "test.tsv"  # 验证集拆分 TSV
    },
    "nfcorpus": {
        "type": "beir_jsonl_tsv",
        "local_dir": LOCAL_BEIR_ROOT / "nfcorpus",
        "queries_jsonl": "queries.jsonl",
        "train_tsv": "train.tsv",
        "valid_tsv": "test.tsv"
    },
    "scifact": {
        "type": "beir_jsonl_tsv",
        "local_dir": LOCAL_BEIR_ROOT / "scifact",
        "queries_jsonl": "queries.jsonl",
        "train_tsv": "train.tsv",
        "valid_tsv": "test.tsv"
    },
    "nq": {
        "type": "huggingface_nq",
        # 无需本地路径，直接从 HF 加载
    },
    "hotpotqa": {
        "type": "beir_jsonl_tsv",
        "local_dir": LOCAL_BEIR_ROOT / "hotpotqa",
        "queries_jsonl": "queries.jsonl",
        "train_tsv": "train.tsv",
        "valid_tsv": "test.tsv"
    }
}

# 日志配置
logging.basicConfig(
    format='%(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
    handlers=[LoggingHandler()],
)

# LLM 模型配置
LLM_MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
BATCH_SIZE = 32  # 根据 GPU 显存调整


# ===================== 数据集加载函数（分类型处理） =====================
def load_msmarco_queries() -> Tuple[List[str], List[str]]:
    """保留 MSMARCO 原有 TSV 加载逻辑"""
    config = DATASET_CONFIGS["msmarco"]
    path_ext_train = DIR_DOWN / "queries" / config["train_file"]
    path_ext_valid = DIR_DOWN / "queries" / config["valid_file"]
    path_tar = DIR_DOWN / config["tar_name"]

    # 下载并解压（首次运行）
    if not os.path.exists(path_ext_train):
        if not os.path.exists(path_tar):
            logging.info(f"Downloading MS MARCO queries to {path_tar}")
            util.http_get(config["url"], str(path_tar))

        logging.info(f"Extracting {path_tar} to {DIR_DOWN / 'queries'}")
        with tarfile.open(path_tar, "r:gz") as tar:
            tar.extractall(path=DIR_DOWN / "queries")

    # 读取训练/验证查询
    qs_train = set()
    with open(path_ext_train, "r", encoding="utf-8") as fin:
        for line in fin:
            _, query = line.strip().split("\t")
            qs_train.add(query)

    qs_valid = set()
    with open(path_ext_valid, "r", encoding="utf-8") as fin:
        for line in fin:
            _, query = line.strip().split("\t")
            if query not in qs_train:
                qs_valid.add(query)

    logging.info(f"Loaded MS MARCO: {len(qs_train)} train, {len(qs_valid)} valid queries")
    return list(qs_train), list(qs_valid)


def load_beir_jsonl_tsv_queries(dataset_name: str) -> Tuple[List[str], List[str]]:
    """加载本地 BEIR 数据集（JSONL+TSV 混合格式）"""
    config = DATASET_CONFIGS[dataset_name]
    local_dir = config["local_dir"]

    # 1. 校验本地目录
    if not local_dir.exists():
        raise FileNotFoundError(f"数据集目录不存在: {local_dir}\n请检查 LOCAL_BEIR_ROOT 配置")

    # 2. 读取 JSONL 获取完整查询字典 {qid: text}
    jsonl_path = local_dir / config["queries_jsonl"]
    if not jsonl_path.exists():
        raise FileNotFoundError(f"查询 JSONL 文件缺失: {jsonl_path}")

    query_dict = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                qid = data["_id"]
                text = data["text"].strip()
                if text:  # 过滤空文本
                    query_dict[qid] = text
            except json.JSONDecodeError:
                logging.warning(f"{dataset_name} JSONL 第{line_num}行格式错误，跳过")
                continue

    # 3. 读取 TSV 获取训练/验证集 qid 列表
    def load_tsv_qids(tsv_path: pathlib.Path) -> List[str]:
        """从 TSV 中提取 qid 列表（TSV 格式：qid \t docid \t label ...）"""
        qids = set()
        with open(tsv_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 0:
                    continue
                qid = parts[0]  # TSV 第一列固定为 qid
                qids.add(qid)
        return list(qids)

    # 训练集 TSV
    train_tsv_path = local_dir/"qrels"/ config["train_tsv"]
    if not train_tsv_path.exists():
        raise FileNotFoundError(f"训练 TSV 文件缺失: {train_tsv_path}")
    train_qids = load_tsv_qids(train_tsv_path)

    # 验证集 TSV
    valid_tsv_path = local_dir/"qrels" / config["valid_tsv"]
    if not valid_tsv_path.exists():
        raise FileNotFoundError(f"验证 TSV 文件缺失: {valid_tsv_path}")
    valid_qids = load_tsv_qids(valid_tsv_path)

    # 4. 映射 qid 到查询文本，去重并过滤
    train_queries = list({query_dict[qid] for qid in train_qids if qid in query_dict})
    valid_queries = list(
        {query_dict[qid] for qid in valid_qids if qid in query_dict and query_dict[qid] not in train_queries})

    # 最终过滤空字符串
    train_queries = [q for q in train_queries if q]
    valid_queries = [q for q in valid_queries if q]

    logging.info(f"Loaded BEIR {dataset_name}: {len(train_queries)} train, {len(valid_queries)} valid queries")
    return train_queries, valid_queries


def load_nq_queries() -> Tuple[List[str], List[str]]:

    from datasets import load_dataset  #

    logging.info("Loading Natural Questions (NQ) train split from Hugging Face...")
    try:
        ds = load_dataset(
            "natural_questions",
            split="train",
            trust_remote_code=True  # 只保留这三个必传参数，足够用！
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load NQ from Hugging Face. Error: {e}\n"
            f"解决方案: 1.确认联网 2.pip install -U datasets 3.检查是否有代理问题"
        )

    all_queries = [ex["question"]["text"].strip() for ex in ds if ex["question"]["text"].strip()]
    logging.info(f"Loaded {len(all_queries)} raw NQ train queries.")

    # 去重（保持顺序）
    unique_queries = list(dict.fromkeys(all_queries))
    logging.info(f"After deduplication: {len(unique_queries)} queries.")

    # 划分 train / valid (95% / 5%)
    split_idx = int(len(unique_queries) * 0.95)
    train_queries = unique_queries[:split_idx]
    valid_queries = unique_queries[split_idx:]

    # 确保验证集无重叠
    train_set = set(train_queries)
    valid_queries = [q for q in valid_queries if q not in train_set]

    logging.info(f"NQ final: {len(train_queries)} train, {len(valid_queries)} valid queries")
    return train_queries, valid_queries


def load_dataset_queries(dataset_name: str) -> Tuple[List[str], List[str]]:
    """统一数据集加载入口"""
    if dataset_name == "msmarco":
        return load_msmarco_queries()
    elif dataset_name in ["fiqa", "nfcorpus", "scifact","hotpotqa"]:
        return load_beir_jsonl_tsv_queries(dataset_name)
    elif dataset_name == "nq":
        return load_nq_queries()  # 👈 新增这一行
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")

_LLM_AUG_MODEL = None
_LLM_AUG_TOKENIZER = None

def _load_llm_for_augmentation(model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
    """懒加载 LLM 模型用于 query 改写"""
    global _LLM_AUG_MODEL, _LLM_AUG_TOKENIZER
    if _LLM_AUG_MODEL is not None:
        return _LLM_AUG_TOKENIZER, _LLM_AUG_MODEL

    logging.info(f"Loading LLM for augmentation: {model_name}")
    try:
        _LLM_AUG_TOKENIZER = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, padding_side="left"
        )
        _LLM_AUG_MODEL = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        _LLM_AUG_MODEL.eval()
        logging.info("✅ LLM loaded successfully for augmentation.")
    except Exception as e:
        logging.error(f"Failed to load LLM for augmentation: {e}")
        raise
    return _LLM_AUG_TOKENIZER, _LLM_AUG_MODEL


def _generate_paraphrase(query: str, num_return: int = 1) -> List[str]:
    """使用 LLM 生成语义等价的 query 改写"""
    tokenizer, model = _load_llm_for_augmentation()

    # 构造清晰指令（中文优化）
    prompt = (
        "你是一个专业的信息检索助手。请将以下用户查询改写成语义完全相同但表达方式不同的中文句子。\n"
        "要求：\n"
        "- 保持原意不变\n"
        "- 使用自然、简洁的中文\n"
        "- 不要添加解释或编号\n"
        "- 每行只输出一个改写结果\n\n"
        f"原始查询：{query}\n\n改写结果："
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=True,
        temperature=0.6,
        top_p=0.9,
        num_return_sequences=num_return,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

    paraphrases = []
    for i, output in enumerate(outputs):
        generated = tokenizer.decode(output[len(inputs["input_ids"][0]):], skip_special_tokens=True)
        # 清理：取第一句，去除多余符号
        para = generated.strip().split("\n")[0].strip(" 1234567890.、-—• ")
        if para and len(para) >= 4 and para != query:
            paraphrases.append(para)
        if len(paraphrases) >= num_return:
            break

    return paraphrases


def augment_queries(queries: List[str], aug_per_query: int = 1) -> List[str]:

    augmented = []
    total_generated = 0

    for q in queries:
        augmented.append(q)  # 保留原始
        try:
            paras = _generate_paraphrase(q, num_return=aug_per_query)
            augmented.extend(paras)
            total_generated += len(paras)
        except Exception as e:
            logging.warning(f"⚠️ LLM augmentation skipped for query (len={len(q)}): {str(e)[:100]}")
            # 即使失败也继续，不中断流程

    logging.info(f"📈 LLM 增强完成: {len(queries)} → {len(augmented)} samples (+{total_generated})")
    return augmented
# ===================== 嵌入保存/加载函数（复用） =====================
def save_llm_embeddings(
        embeddings: torch.Tensor,
        queries: List[str],
        split: str,
        save_dir: pathlib.Path,
        model_name: str,
        dataset_name: str
):
    save_dir = save_dir / dataset_name
    save_dir.mkdir(exist_ok=True, parents=True)

    # 保存嵌入张量
    embed_path = save_dir / f"qwen_embeddings_{split}.pt"
    torch.save(embeddings, embed_path)

    # 保存元信息
    meta_info = {
        "model_name": model_name,
        "dataset_name": dataset_name,
        "embed_dim": embeddings.shape[1],
        "num_samples": len(queries),
        "split": split,
        "query_lengths": [len(q) for q in queries]
    }
    meta_path = save_dir / f"qwen_embeddings_{split}_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_info, f, indent=4)

    # 保存查询文本
    text_path = save_dir / f"queries_{split}.txt"
    with open(text_path, "w", encoding="utf-8") as f:
        f.write("\n".join(queries))

    logging.info(f"✅ {dataset_name} - {split} saved: {embed_path} (shape: {embeddings.shape})")


def load_llm_embeddings(split: str, save_dir: pathlib.Path, dataset_name: str) -> Tuple[torch.Tensor, List[str]]:
    save_dir = save_dir / dataset_name
    embed_path = save_dir / f"qwen_embeddings_{split}.pt"
    text_path = save_dir / f"queries_{split}.txt"
    meta_path = save_dir / f"qwen_embeddings_{split}_meta.json"

    embeddings = torch.load(embed_path)
    with open(text_path, "r", encoding="utf-8") as f:
        queries = [line.strip() for line in f.readlines()]
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # 校验
    assert embeddings.shape[0] == len(queries), "嵌入和文本数量不匹配"
    assert embeddings.shape[1] == meta["embed_dim"], "嵌入维度不匹配"

    logging.info(f"✅ Loaded {dataset_name} - {split}: {len(queries)} samples, dim={meta['embed_dim']}")
    return embeddings, queries


def process_dataset(dataset_name: str, model: SentenceTransformer):
    try:
        train_queries, valid_queries = load_dataset_queries(dataset_name)
    except Exception as e:
        logging.error(f"加载 {dataset_name} 失败: {str(e)}", exc_info=True)
        return

    original_train_count = len(train_queries)

    # ========== 仅对指定数据集增强 ==========
    if dataset_name in DATASETS_TO_AUGMENT:
        logging.info(f"🔍 对 {dataset_name} 启用数据增强（原始训练样本: {original_train_count}）...")
        train_queries = augment_queries(train_queries, aug_per_query=AUG_PER_QUERY)
        logging.info(f"   → 增强后训练样本: {len(train_queries)}")
    else:
        logging.info(f"⏭️ 跳过增强（{dataset_name} 训练样本: {original_train_count}）")
    # ======================================

    # 编码训练集
    logging.info(f"Encoding {dataset_name} train queries...")
    train_embeddings = model.encode(
        train_queries,
        prompt_name="query",
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    # 验证集始终不增强
    logging.info(f"Encoding {dataset_name} valid queries...")
    valid_embeddings = model.encode(
        valid_queries,
        prompt_name="query",
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    # 保存
    save_llm_embeddings(train_embeddings, train_queries, "train", DIR_LLM_EMBEDS, LLM_MODEL_NAME, dataset_name)
    save_llm_embeddings(valid_embeddings, valid_queries, "valid", DIR_LLM_EMBEDS, LLM_MODEL_NAME, dataset_name)

def main(datasets: List[str] = None):
    """主函数：批量处理数据集"""
    if datasets is None:
        datasets = list(DATASET_CONFIGS.keys())  # 默认处理所有数据集

    # 加载 LLM 模型
    logging.info(f"Loading model: {LLM_MODEL_NAME}")
    model = SentenceTransformer(
        LLM_MODEL_NAME,
        model_kwargs={"device_map": "auto", "torch_dtype": torch.bfloat16},
        tokenizer_kwargs={"padding_side": "left"}
    )
    model = model.to("cuda")

    # 逐个处理数据集
    for ds_name in datasets:
        logging.info(f"\n========== Processing {ds_name} ==========")
        process_dataset(ds_name, model)

    logging.info("\n🎉 所有数据集处理完成！")


if __name__ == "__main__":
    # ===================== 配置修改点 =====================
    # 1. 修改 LOCAL_BEIR_ROOT 为你的本地数据集根目录
    #    示例: LOCAL_BEIR_ROOT = pathlib.Path("/home/user/beir_datasets")
    # 2. 可选：指定要处理的数据集
    main(datasets=["fiqa", "nfcorpus", "scifact", "hotpotqa"])  #
