import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from datasets import Dataset, DatasetDict
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)


# -------------------------- 一、配置参数（可根据需求修改） --------------------------
class Config:
    # 模型配置 - 修改为本地模型路径
    model_path = "./bert-base-uncased"  # 本地bert-base-uncased模型路径
    num_labels = 2  # 分类任务的类别数（如情感分析：正/负→2类）
    max_seq_len = 128  # 句子最大长度（不超过BERT默认512）

    # 数据配置 - 英文数据集
    data_path = "your_english_dataset.csv"  # 英文数据集路径
    text_col = "text"  # 数据集中“文本”列的列名
    label_col = "label"  # 数据集中“标签”列的列名（标签需为0/1/2...的整数）

    # 训练配置
    output_dir = "./bert_english_text_classification"  # 模型输出目录
    batch_size = 16  # 批次大小（根据GPU显存调整，显存小则设8）
    epochs = 30  # 训练轮数
    learning_rate = 2e-5  # BERT常用学习率（1e-5~5e-5）
    weight_decay = 0.01  # 权重衰减（防止过拟合）
    warmup_ratio = 0.1  # 学习率预热比例（前10%步数线性升温）
    logging_steps = 50  # 每50步打印一次日志
    save_steps = 200  # 每200步保存一次模型
    eval_steps = 50  # 每50步评估一次
    device = "cuda" if torch.cuda.is_available() else "cpu"  # 设备（优先用GPU）


# 初始化配置
config = Config()


# -------------------------- 二、加载与预处理数据集 --------------------------
def load_and_preprocess_data():
    """
    加载自定义英文数据集（CSV格式），并通过Hugging Face Dataset格式处理
    数据集需包含两列：text_col（文本）、label_col（标签，整数类型）
    """
    # 1. 加载CSV数据
    df = pd.read_csv(config.data_path)
    # 检查标签是否为整数（若不是需转换，如文本标签→整数映射）
    assert df[config.label_col].dtype == "int64", "标签列需为整数类型（0/1/2...）"

    # 2. 划分训练集/测试集（8:2）
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df[config.label_col])

    # 3. 转换为Hugging Face Dataset格式（便于后续处理）
    train_dataset = Dataset.from_pandas(train_df[[config.text_col, config.label_col]])
    test_dataset = Dataset.from_pandas(test_df[[config.text_col, config.label_col]])
    dataset_dict = DatasetDict({
        "train": train_dataset,
        "test": test_dataset
    })

    # 4. 加载本地BERT分词器
    tokenizer = BertTokenizerFast.from_pretrained(config.model_path)

    # 5. 定义分词函数（将文本转换为BERT输入格式：input_ids, attention_mask, token_type_ids）
    def tokenize_function(examples):
        return tokenizer(
            examples[config.text_col],
            max_length=config.max_seq_len,
            truncation=True,  # 超过max_seq_len则截断
            padding="max_length",  # 不足max_seq_len则补全
            return_overflowing_tokens=False
        )

    # 6. 对数据集应用分词（批量处理，加速）
    tokenized_datasets = dataset_dict.map(
        tokenize_function,
        batched=True,  # 批量处理（效率更高）
        remove_columns=[config.text_col]  # 分词后删除原始文本列（无需保留）
    )

    # 7. 重命名标签列为“labels”（Hugging Face模型默认接收“labels”作为标签列名）
    tokenized_datasets = tokenized_datasets.rename_column(config.label_col, "labels")

    # 8. 转换为PyTorch张量格式（trainer需张量输入）
    tokenized_datasets.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    return tokenized_datasets, tokenizer


# 执行数据加载与预处理
tokenized_datasets, tokenizer = load_and_preprocess_data()


# -------------------------- 三、定义评估指标（准确率、精确率、召回率、F1） --------------------------
def compute_metrics(eval_pred):
    """
    计算评估指标，Trainer会自动调用该函数进行评估
    eval_pred：包含模型预测输出（logits）和真实标签（labels）的元组
    """
    logits, labels = eval_pred
    # 从logits中取概率最大的类别作为预测结果（logits形状：[batch_size, num_labels]）
    predictions = np.argmax(logits, axis=-1)

    # 计算准确率
    accuracy = accuracy_score(labels, predictions)
    # 计算精确率、召回率、F1（macro：对多类任务取平均，binary：二分类专用）
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary" if config.num_labels == 2 else "macro"
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# -------------------------- 四、初始化模型与训练组件 --------------------------
def init_model_and_trainer(tokenized_datasets, tokenizer):
    """
    初始化BERT分类模型、数据整理器、训练参数、Trainer
    """
    # 1. 从本地加载BERT分类模型（num_labels=类别数）
    model = BertForSequenceClassification.from_pretrained(
        config.model_path,
        num_labels=config.num_labels
    ).to(config.device)  # 加载到指定设备（GPU/CPU）

    # 2. 数据整理器（自动处理padding，确保同批次句子长度一致）
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 3. 定义训练参数（TrainingArguments是Hugging Face的核心配置类）
    training_args = TrainingArguments(
        output_dir=config.output_dir,  # 模型/日志/检查点输出目录
        per_device_train_batch_size=config.batch_size,  # 训练时每设备批次大小
        per_device_eval_batch_size=config.batch_size * 2,  # 评估时批次可加倍（不影响训练）
        num_train_epochs=config.epochs,  # 训练轮数
        learning_rate=config.learning_rate,  # 学习率
        weight_decay=config.weight_decay,  # 权重衰减（防止过拟合）
        warmup_ratio=config.warmup_ratio,  # 学习率预热比例
        logging_dir=f"{config.output_dir}/logs",  # 日志保存目录
        logging_steps=config.logging_steps,  # 日志打印频率
        save_steps=config.save_steps,  # 模型保存频率
        eval_steps=config.eval_steps,  # 评估频率
        evaluation_strategy="steps",  # 按“步数”评估（可选“epoch”按轮次评估）
        save_strategy="steps",  # 按“步数”保存模型
        load_best_model_at_end=True,  # 训练结束后加载“最佳模型”（按eval_loss或eval_f1判断）
        metric_for_best_model="f1",  # 用“F1分数”判断最佳模型（也可设为accuracy）
        greater_is_better=True,  # F1/准确率越大越好
        fp16=torch.cuda.is_available(),  # 若有GPU，启用混合精度训练（加速且省显存）
        seed=42,  # 随机种子（确保实验可复现）
        disable_tqdm=False  # 显示训练进度条（设为True则隐藏）
    )

    # 4. 初始化Trainer（Hugging Face封装好的训练器，无需手动写训练循环）
    trainer = Trainer(
        model=model,  # 待训练的BERT模型
        args=training_args,  # 训练参数
        train_dataset=tokenized_datasets["train"],  # 训练集
        eval_dataset=tokenized_datasets["test"],  # 测试集
        compute_metrics=compute_metrics,  # 评估指标函数
        data_collator=data_collator,  # 数据整理器
        tokenizer=tokenizer  # 分词器（用于保存模型时自动包含分词器配置）
    )

    return trainer, model


# 执行模型与Trainer初始化
trainer, model = init_model_and_trainer(tokenized_datasets, tokenizer)


# -------------------------- 五、开始训练与测试 --------------------------
def train_and_evaluate():
    """
    执行训练、评估，并保存最终模型
    """
    print(f"开始训练，设备：{config.device}，模型：{config.model_path}")
    # 1. 启动训练
    trainer.train()

    # 2. 训练结束后，在测试集上做最终评估
    print("\n训练结束，开始测试集最终评估...")
    eval_results = trainer.evaluate(eval_dataset=tokenized_datasets["test"])
    print(f"测试集评估结果：")
    print(f"准确率（Accuracy）：{eval_results['eval_accuracy']:.4f}")
    print(f"精确率（Precision）：{eval_results['eval_precision']:.4f}")
    print(f"召回率（Recall）：{eval_results['eval_recall']:.4f}")
    print(f"F1分数：{eval_results['eval_f1']:.4f}")

    # 3. 保存最终模型（包含分词器，方便后续推理）
    final_model_dir = f"{config.output_dir}/final_model"
    model.save_pretrained(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)
    print(f"\n最终模型已保存至：{final_model_dir}")


# 执行训练与评估
train_and_evaluate()


# -------------------------- 六、使用训练好的模型进行推理（预测新文本） --------------------------
def predict_new_text(text, model_dir):
    """
    用训练好的模型预测新文本的类别
    text：待预测的单个文本
    model_dir：训练好的模型目录（即final_model_dir）
    """
    # 1. 加载保存的模型和分词器
    loaded_tokenizer = BertTokenizerFast.from_pretrained(model_dir)
    loaded_model = BertForSequenceClassification.from_pretrained(model_dir).to(config.device)
    loaded_model.eval()  # 切换到评估模式（关闭Dropout等训练特有层）

    # 2. 预处理新文本（与训练时一致）
    inputs = loaded_tokenizer(
        text,
        max_length=config.max_seq_len,
        truncation=True,
        padding="max_length",
        return_tensors="pt"  # 返回PyTorch张量
    ).to(config.device)  # 加载到指定设备

    # 3. 模型预测（关闭梯度计算，加速推理）
    with torch.no_grad():
        outputs = loaded_model(** inputs)
        logits = outputs.logits  # 模型输出的logits（未经过softmax）
        predictions = torch.argmax(logits, dim=-1).cpu().numpy()  # 取概率最大的类别

    return int(predictions[0])  # 返回预测类别（整数）


# 推理示例（训练完成后可调用）
if __name__ == "__main__":
    # 预测示例文本（英文文本）
    test_text1 = "This movie is amazing! The plot is engaging and the acting is top-notch."  # 假设标签1（正面）
    test_text2 = "Terrible restaurant, the food was cold and the service was rude."  # 假设标签0（负面）

    # 加载训练好的模型并预测
    final_model_dir = f"{config.output_dir}/final_model"
    pred1 = predict_new_text(test_text1, final_model_dir)
    pred2 = predict_new_text(test_text2, final_model_dir)

    print(f"\n推理示例：")
    print(f"Text 1: {test_text1} → Predicted label: {pred1}")
    print(f"Text 2: {test_text2} → Predicted label: {pred2}")
