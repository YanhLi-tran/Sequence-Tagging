
# 序列标注任务 - BERT vs LLM

这是一个模块化的序列标注任务项目，支持使用BERT和LLM（DeepSeek API）进行命名实体识别，支持多种训练和推理选项。

## 功能特性

- 模块化架构，BERT和LLM模型完全独立
- BERT支持CRF层和LoRA微调
- LLM支持Prompt和SFT两种模式
- 完整的可视化功能，包括数据统计、结果对比等
- 使用Span-F1进行公平评估
- 支持命令行参数配置

## 项目结构

```
.
├── bert_model/                 # BERT模型模块
│   ├── dataset/                # BERT数据处理
│   │   ├── __init__.py
│   │   ├── data_loader.py      # 数据加载
│   │   ├── data_processor.py   # 数据处理
│   │   └── tokenizer.py       # BERT分词器
│   ├── model/                  # BERT模型定义
│   │   ├── __init__.py
│   │   ├── crf.py             # CRF层
│   │   └── bert_crf.py        # BERT+CRF模型
│   ├── train/                  # BERT训练
│   │   ├── __init__.py
│   │   └── trainer.py         # BERT训练器
│   ├── evaluate/               # BERT评估
│   │   ├── __init__.py
│   │   └── evaluator.py       # BERT评估器
│   └── __init__.py
├── llm_model/                  # LLM模型模块
│   ├── dataset/                # LLM数据处理
│   │   ├── __init__.py
│   │   ├── data_loader.py     # 数据加载
│   │   └── data_processor.py  # 数据处理
│   ├── model/                  # LLM模型定义
│   │   ├── __init__.py
│   │   └── llm_api.py         # DeepSeek API模型
│   ├── train/                  # LLM训练
│   │   ├── __init__.py
│   │   └── trainer.py         # LLM训练器
│   ├── evaluate/               # LLM评估
│   │   ├── __init__.py
│   │   └── evaluator.py       # LLM评估器
│   └── __init__.py
├── visualization/              # 可视化模块（共享）
│   ├── __init__.py
│   └── visualizer.py          # 可视化工具
├── outputs/                   # 输出目录
│   └── figures/               # 图表
├── main.py                    # 主程序入口
├── requirements.txt            # 依赖包
└── README.md
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 基本用法

```bash
# 仅使用BERT
python main.py --model_type bert

# 仅使用LLM（需要API Key）
python main.py --model_type llm --llm_api_key YOUR_API_KEY

# 同时使用BERT和LLM
python main.py --model_type both --llm_api_key YOUR_API_KEY
```

### 完整参数说明

```bash
python main.py \
    --data_dir E:/BaiduNetdiskDownload/peoples_daily \
    --output_dir ./outputs \
    --model_type both \
    --use_crf \
    --use_lora \
    --lora_rank 8 \
    --llm_mode zero_shot \
    --llm_api_key YOUR_API_KEY \
    --bert_model bert-base-chinese \
    --max_len 128 \
    --batch_size 32 \
    --num_epochs 3 \
    --learning_rate 2e-5 \
    --do_train \
    --do_eval \
    --do_visualize
```

### 参数详解

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data_dir` | 数据集目录 | E:/BaiduNetdiskDownload/peoples_daily |
| `--output_dir` | 输出目录 | ./outputs |
| `--model_type` | 模型类型 (bert/llm/both) | both |
| `--use_crf` | BERT是否使用CRF | True |
| `--no_crf` | BERT不使用CRF | - |
| `--use_lora` | BERT是否使用LoRA | False |
| `--lora_rank` | LoRA rank | 8 |
| `--llm_mode` | LLM模式 (zero_shot/few_shot/sft_lora) | zero_shot |
| `--llm_api_key` | DeepSeek API Key | - |
| `--llm_base_url` | DeepSeek API Base URL | https://api.deepseek.com |
| `--llm_model` | LLM模型名称 | deepseek-chat |
| `--bert_model` | BERT预训练模型 | bert-base-chinese |
| `--max_len` | 最大序列长度 | 128 |
| `--batch_size` | 批次大小 | 32 |
| `--num_epochs` | 训练轮数 | 3 |
| `--learning_rate` | 学习率 | 2e-5 |
| `--do_train` | 是否训练 | True |
| `--do_eval` | 是否评估 | True |
| `--do_visualize` | 是否可视化 | True |
| `--checkpoint_dir` | 模型checkpoint目录 | None |

## 数据集

项目使用人民日报命名实体识别数据集，包含以下标签：
- O: 非实体
- B-PER, I-PER: 人名
- B-ORG, I-ORG: 组织机构
- B-LOC, I-LOC: 地点

## 评估指标

- Span-F1: 实体级别的F1分数
- Token-F1: Token级别的F1分数
- Precision, Recall: 精确率和召回率
- 各实体类型的单独指标

## 输出文件

- `outputs/bert_results.json`: BERT评估结果
- `outputs/llm_results.json`: LLM评估结果
- `outputs/bert_predictions.json`: BERT预测结果
- `outputs/llm_predictions.json`: LLM预测结果
- `outputs/figures/*.png`: 各类可视化图表

## BERT和LLM模型对比

### BERT模型特点
- 使用BERT作为编码器，支持BERT+CRF或BERT+Softmax
- 支持LoRA微调，可减少参数量
- 需要本地训练，对硬件要求较高
- 适合小规模数据集，训练速度快

### LLM模型特点
- 使用DeepSeek API进行推理，无需本地训练
- 支持Prompt和SFT两种模式
- 对硬件要求低，但需要API调用费用
- 适合快速原型验证，泛化能力强

## 注意事项

1. 使用LLM需要DeepSeek API Key，请前往 https://platform.deepseek.com/ 获取
2. 确保数据集路径正确
3. 首次运行会自动下载BERT预训练模型
4. 训练BERT建议使用GPU
5. BERT和LLM模型完全独立，可单独使用
