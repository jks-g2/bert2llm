
import os
import json
import argparse
import random
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
import torch.nn as nn
from torch.utils.data import Dataset, Subset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed
)
from sklearn.metrics import classification_report


class QuerySelectorDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length=64):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        query = sample["query"]
        label = int(sample["label"])
        encoding = self.tokenizer(
            query,
            truncation=True,
            padding=False,
            max_length=self.max_length,
            return_tensors=None
        )
        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "labels": label
        }


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)

    # 基础指标
    report = classification_report(labels, preds, output_dict=True, zero_division=0)

    # 新增：统计被判为 label=1 的总数
    num_pred_label_1 = int(np.sum(preds == 1))
    total_samples = len(preds)
    ratio_pred_label_1 = num_pred_label_1 / total_samples

    return {
        "accuracy": report["accuracy"],
        "f1_macro": report["macro avg"]["f1-score"],
        "f1_label_1": report["1"]["f1-score"],
        "recall_label_1": report["1"]["recall"],
        "precision_label_1": report["1"]["precision"],
        # 新增指标 ↓
        "num_pred_label_1": num_pred_label_1,
        "total_samples": total_samples,
        "ratio_pred_label_1": ratio_pred_label_1,  # 关键！大模型调用比例
    }


class WeightedTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32).to(self.args.device)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", type=str, required=True, help="Path to full JSON dataset (must contain 'cos_sim')")
    parser.add_argument("--output_dir", type=str, default="./selector_output")
    parser.add_argument("--model_name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--max_length", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--eval_ratio", type=float, default=0.1, help="Proportion of data for validation")
    parser.add_argument("--logging_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    # 🔥 新增参数：cos_sim 阈值
    parser.add_argument("--threshold", type=float, default=0.78, help="Threshold for labeling: label=1 if cos_sim < threshold")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # Load full dataset
    with open(args.data_file, "r", encoding="utf-8") as f:
        raw_samples = json.load(f)
    print(f"📁 Loaded {len(raw_samples)} samples")

    #  动态生成 labels based on cos_sim and threshold
    all_samples = []
    cos_sims = []
    for sample in raw_samples:
        if "cos_sim" not in sample:
            raise ValueError(f"Sample missing 'cos_sim': {sample}")
        cos_sim = float(sample["cos_sim"])
        cos_sims.append(cos_sim)
        label = 1 if cos_sim < args.threshold else 0
        new_sample = {
            "query": sample["query"],
            "label": label,
            # 可选：保留原始字段
            # "cos_sim": cos_sim,
            # "qid": sample.get("qid", "")
        }
        all_samples.append(new_sample)

    # 打印统计信息
    labels = [s["label"] for s in all_samples]
    ratio_label_1 = sum(labels) / len(labels)
    print(f"🎯 Using threshold = {args.threshold}")
    print(f"📊 Generated labels: label=1 ratio = {ratio_label_1:.2%} ({sum(labels)}/{len(labels)})")
    print(f"📈 cos_sim stats: min={min(cos_sims):.4f}, max={max(cos_sims):.4f}, mean={np.mean(cos_sims):.4f}")

    # Shuffle and split
    random.seed(args.seed)
    random.shuffle(all_samples)
    n_eval = int(len(all_samples) * args.eval_ratio)
    eval_samples = all_samples[:n_eval]
    train_samples = all_samples[n_eval:]
    print(f"SplitOptions: Train={len(train_samples)}, Eval={len(eval_samples)}")

    # Compute class weights on TRAIN set only
    train_labels = [int(s["label"]) for s in train_samples]
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=train_labels
    )
    print(f"⚖️ Class weights: label=0 → {class_weights[0]:.3f}, label=1 → {class_weights[1]:.3f}")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        problem_type="single_label_classification"
    )

    # Datasets
    train_dataset = QuerySelectorDataset(train_samples, tokenizer, args.max_length)
    eval_dataset = QuerySelectorDataset(eval_samples, tokenizer, args.max_length)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        logging_steps=args.logging_steps,
        save_steps=args.eval_steps,
        eval_steps=args.eval_steps,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=4,
        remove_unused_columns=False,
        seed=args.seed,
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("🚀 Starting training with validation...")
    trainer.train()

    # Final evaluation
    print("\n🔍 Final evaluation on validation set:")
    metrics = trainer.evaluate()
    print(f"  recall_label_1: {metrics['eval_recall_label_1']:.4f}")
    print(f"  precision_label_1: {metrics['eval_precision_label_1']:.4f}")
    print(f"  f1_label_1: {metrics['eval_f1_label_1']:.4f}")

    # Save final model
    final_dir = os.path.join(args.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    # 🔥 保存使用的阈值到配置文件（便于推理时使用）
    with open(os.path.join(final_dir, "threshold.txt"), "w") as f:
        f.write(str(args.threshold))
    print(f"\n✅ Model saved to: {final_dir}")
    print(f"  ➤ Threshold used: {args.threshold}")
    print(f"  ➤ 大模型调用比例: {metrics['eval_ratio_pred_label_1']:.2%} "
          f"({metrics['eval_num_pred_label_1']} / {metrics['eval_total_samples']})")


if __name__ == "__main__":
    main()