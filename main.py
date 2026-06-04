
import argparse
import json
import os
import sys
from typing import List, Dict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bert_model.dataset import load_data, load_label_names, DataProcessor
from bert_model.model import BertCrfForTokenClassification
from bert_model.train import BertTrainer
from bert_model.evaluate import Evaluator as BertEvaluator

from llm_model.model import DeepSeekAPIModel
from llm_model.train import LLMTrainer
from llm_model.evaluate import Evaluator as LLMEvaluator

from visualization import Visualizer

import torch
from transformers import BertTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description='序列标注任务 - BERT vs LLM')
    
    parser.add_argument('--data_dir', type=str,
                        default='E:/BaiduNetdiskDownload/peoples_daily',
                        help='数据集目录')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='输出目录')
    
    parser.add_argument('--model_type', type=str, choices=['bert', 'llm', 'both'],
                        default='both', help='模型类型')
    
    parser.add_argument('--use_crf', action='store_true', default=True,
                        help='BERT是否使用CRF')
    parser.add_argument('--no_crf', action='store_false', dest='use_crf',
                        help='BERT不使用CRF')
    
    parser.add_argument('--llm_mode', type=str, choices=['zero_shot', 'few_shot', 'sft_lora'],
                        default='zero_shot', help='LLM模式 (zero_shot/few_shot/sft_lora)')
    parser.add_argument('--llm_api_key', type=str,
                        help='DeepSeek API Key')
    parser.add_argument('--llm_base_url', type=str,
                        default='https://api.deepseek.com',
                        help='DeepSeek API Base URL')
    parser.add_argument('--llm_model', type=str, default='deepseek-chat',
                        help='LLM模型名称（API模式）')
    parser.add_argument('--llm_local_model', type=str,
                        help='本地LLM模型路径（如Qwen2）')
    
    # LoRA 参数
    parser.add_argument('--lora_rank', type=int, default=8,
                        help='LoRA秩（仅sft_lora模式有效）')
    parser.add_argument('--lora_alpha', type=int, default=32,
                        help='LoRA alpha（仅sft_lora模式有效）')
    parser.add_argument('--lora_dropout', type=float, default=0.05,
                        help='LoRA dropout（仅sft_lora模式有效）')
    
    parser.add_argument('--bert_model', type=str,
                        default='bert-base-chinese',
                        help='BERT预训练模型')
    parser.add_argument('--max_len', type=int, default=128,
                        help='最大序列长度')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--num_epochs', type=int, default=3,
                        help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='学习率')
    
    parser.add_argument('--do_train', action='store_true', default=True,
                        help='是否训练')
    parser.add_argument('--no_train', action='store_false', dest='do_train',
                        help='不训练')
    parser.add_argument('--do_eval', action='store_true', default=True,
                        help='是否评估')
    parser.add_argument('--no_eval', action='store_false', dest='do_eval',
                        help='不评估')
    parser.add_argument('--do_visualize', action='store_true', default=True,
                        help='是否可视化')
    parser.add_argument('--no_visualize', action='store_false', dest='do_visualize',
                        help='不可视化')
    
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                        help='模型checkpoint目录（用于继续训练；不指定则从头训练）')
    
    parser.add_argument('--llm_device', type=str, default=None,
                        help='LLM使用的设备（cpu/cuda，默认自动检测）')
    
    return parser.parse_args()


def predict_bert(model, tokenizer, data, id2tag, use_crf=True, device='cuda'):
    """
    使用BERT模型进行预测
    
    Args:
        model: BERT模型
        tokenizer: BERT分词器
        data: 数据列表
        id2tag: id到标签的映射
        use_crf: 是否使用CRF
        device: 设备
    
    Returns:
        预测结果列表
    """
    predictions = []
    model.eval()
    
    with torch.no_grad():
        for item in data:
            tokens = item['tokens']
            
            encoding = tokenizer(
                tokens,
                is_split_into_words=True,
                max_length=128,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(device)
            attention_mask = encoding['attention_mask'].to(device)
            
            pred_ids = model.predict(input_ids, attention_mask, use_crf=use_crf)[0]
            
            word_ids = encoding.word_ids()
            pred_tags = []
            last_word_idx = None
            for idx, word_idx in enumerate(word_ids):
                if word_idx is None:
                    continue
                if word_idx != last_word_idx:
                    if idx < len(pred_ids):
                        pred_tags.append(id2tag[pred_ids[idx]])
                    else:
                        pred_tags.append('O')
                    last_word_idx = word_idx
            
            while len(pred_tags) < len(tokens):
                pred_tags.append('O')
            pred_tags = pred_tags[:len(tokens)]
            
            predictions.append(pred_tags)
    
    return predictions


def main():
    args = parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 60)
    print("加载数据...")
    print("=" * 60)
    
    train_data = load_data(os.path.join(args.data_dir, 'train.json'))
    val_data = load_data(os.path.join(args.data_dir, 'validation.json'))
    test_data = load_data(os.path.join(args.data_dir, 'test.json'))
    label_names = load_label_names(os.path.join(args.data_dir, 'label_names.json'))
    
    tag2id = {tag: i for i, tag in enumerate(label_names)}
    id2tag = {i: tag for i, tag in enumerate(label_names)}
    
    print(f"训练集: {len(train_data)} 条")
    print(f"验证集: {len(val_data)} 条")
    print(f"测试集: {len(test_data)} 条")
    print(f"标签: {label_names}")
    
    data_processor = DataProcessor(label_names)
    visualizer = Visualizer(os.path.join(args.output_dir, 'figures'))
    bert_evaluator = BertEvaluator(label_names)
    llm_evaluator = LLMEvaluator(label_names)
    
    if args.do_visualize:
        print("\n" + "=" * 60)
        print("绘制训练集统计...")
        print("=" * 60)
        train_stats = data_processor.get_statistics(train_data)
        visualizer.plot_data_statistics(
            train_stats,
            title="训练集统计",
            save_name="train_stats.png"
        )
    
    bert_results = None
    llm_results = None
    bert_predictions = None
    llm_predictions = None
    
    if args.model_type in ['bert', 'both']:
        print("\n" + "=" * 60)
        print("BERT模型处理...")
        print("=" * 60)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {device}")
        
        trainer = BertTrainer(
            model_name=args.bert_model,
            num_labels=len(label_names),
            use_crf=args.use_crf
        )
        
        if args.checkpoint_dir and os.path.exists(args.checkpoint_dir):
            print(f"加载checkpoint: {args.checkpoint_dir}")
            trainer.load_from_checkpoint(args.checkpoint_dir)
        else:
            trainer.load_model()
        
        model_suffix = '_crf' if args.use_crf else '_nocrf'
        model_dir = os.path.join(args.output_dir, f'bert_model{model_suffix}')
        
        if args.do_train:
            print("开始训练...")
            trainer.train(
                train_data=train_data,
                val_data=val_data,
                tag2id=tag2id,
                output_dir=model_dir,
                num_train_epochs=args.num_epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                max_len=args.max_len
            )
            trainer.save_model(model_dir)
        
        if args.do_eval:
            print("BERT模型预测...")
            bert_tokenizer = BertTokenizer.from_pretrained(args.bert_model)
            if trainer.tokenizer is None:
                trainer.tokenizer = bert_tokenizer
            
            bert_predictions = predict_bert(
                trainer.model,
                bert_tokenizer,
                test_data,
                id2tag,
                use_crf=args.use_crf,
                device=device
            )
            
            true_tags = [item['ner_tags'] for item in test_data]
            bert_results = bert_evaluator.evaluate(true_tags, bert_predictions)
            
            print("\nBERT评估结果:")
            bert_evaluator.print_results(bert_results)
            
            bert_result_file = os.path.join(args.output_dir, f'bert_results{model_suffix}.json')
            with open(bert_result_file, 'w', encoding='utf-8') as f:
                json.dump(bert_results, f, ensure_ascii=False, indent=2)
            print(f"BERT结果已保存到 {bert_result_file}")
            
            bert_pred_file = os.path.join(args.output_dir, f'bert_predictions{model_suffix}.json')
            with open(bert_pred_file, 'w', encoding='utf-8') as f:
                json.dump(bert_predictions, f, ensure_ascii=False, indent=2)
            print(f"BERT预测已保存到 {bert_pred_file}")
    
    if args.model_type in ['llm', 'both']:
        print("\n" + "=" * 60)
        print("LLM模型处理...")
        print("=" * 60)
        
        llm_trainer = None
        
        if args.llm_local_model is not None:
            if args.llm_mode == "sft_lora":
                from llm_model.train import Qwen2LoRATrainer
                print(f"使用本地LLM模型进行LoRA微调: {args.llm_local_model}")
                llm_trainer = Qwen2LoRATrainer(
                    model_path=args.llm_local_model, 
                    mode="sft_lora",
                    lora_rank=args.lora_rank,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=args.lora_dropout,
                    device=args.llm_device
                )
                
                # 检查是否有checkpoint可以加载
                if args.checkpoint_dir and os.path.exists(args.checkpoint_dir):
                    print(f"从checkpoint继续训练: {args.checkpoint_dir}")
                    llm_trainer.load_from_checkpoint(args.checkpoint_dir)
                else:
                    print("从头开始训练（不加载旧checkpoint）")
                    llm_trainer.load_model(use_lora=True)
            else:
                from llm_model.model import Qwen2LocalModel
                print(f"使用本地LLM模型: {args.llm_local_model}")
                llm_trainer = Qwen2LocalModel(model_path=args.llm_local_model, device=args.llm_device)
        elif args.llm_api_key is not None:
            llm_trainer = LLMTrainer(
                api_key=args.llm_api_key,
                base_url=args.llm_base_url,
                model_name=args.llm_model,
                mode=args.llm_mode
            )
        else:
            print("警告: 未提供LLM API Key或本地模型路径，跳过LLM处理")
        
        if llm_trainer is not None:
            print(f"LLM模式: {args.llm_mode}")
            
            test_subset = test_data[:100]
            
            if args.llm_mode == "sft_lora" and args.do_train:
                print("开始LoRA微调...")
                llm_trainer.train(
                    train_data=train_data[:500],  # 取前500条训练
                    val_data=val_data[:100],
                    output_dir=os.path.join(args.output_dir, 'llm_lora_model'),
                    num_train_epochs=args.num_epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate
                )
            
            print(f"对测试集前 {len(test_subset)} 条进行预测...")
            
            few_shot_examples = None
            if args.llm_mode == "few_shot":
                import random
                few_shot_examples = random.sample(train_data, min(5, len(train_data)))
                print(f"使用 {len(few_shot_examples)} 个 few-shot 示例")
            
            llm_predictions = llm_trainer.predict(test_subset, mode=args.llm_mode, examples=few_shot_examples)
            
            true_tags = [item['ner_tags'] for item in test_subset]
            llm_results = llm_evaluator.evaluate(true_tags, llm_predictions)
            
            print("\nLLM评估结果:")
            llm_evaluator.print_results(llm_results)
            
            # 根据使用API还是本地模型添加前缀
            if args.llm_api_key is not None:
                llm_mode_suffix = f"_api_{args.llm_mode}"
            else:
                llm_mode_suffix = f"_{args.llm_mode}"
            
            llm_result_file = os.path.join(args.output_dir, f'llm_results{llm_mode_suffix}.json')
            with open(llm_result_file, 'w', encoding='utf-8') as f:
                json.dump(llm_results, f, ensure_ascii=False, indent=2)
            print(f"LLM结果已保存到 {llm_result_file}")
            
            llm_pred_file = os.path.join(args.output_dir, f'llm_predictions{llm_mode_suffix}.json')
            with open(llm_pred_file, 'w', encoding='utf-8') as f:
                json.dump(llm_predictions, f, ensure_ascii=False, indent=2)
            print(f"LLM预测已保存到 {llm_pred_file}")
    
    if args.do_visualize:
        if bert_predictions:
            crf_suffix = '_crf' if args.use_crf else '_nocrf'
            visualizer.plot_prediction_stats(
                bert_predictions,
                title=f"BERT预测结果统计{'(CRF)' if args.use_crf else '(无CRF)'}",
                save_name=f"bert_prediction_stats{crf_suffix}.png"
            )
            
            true_tags = [item['ner_tags'] for item in test_data]
            visualizer.plot_confusion_matrix(
                true_tags,
                bert_predictions,
                label_names,
                title=f"BERT混淆矩阵{'(CRF)' if args.use_crf else '(无CRF)'}",
                save_name=f"bert_confusion_matrix{crf_suffix}.png"
            )
        
        if llm_predictions:
            if args.llm_api_key is not None:
                llm_mode_suffix = f"_api_{args.llm_mode}"
                llm_mode_title = f"API-{args.llm_mode}"
            else:
                llm_mode_suffix = f"_{args.llm_mode}"
                llm_mode_title = args.llm_mode
            
            visualizer.plot_prediction_stats(
                llm_predictions,
                title=f"LLM预测结果统计({llm_mode_title})",
                save_name=f"llm_prediction_stats{llm_mode_suffix}.png"
            )
            
            test_subset = test_data[:100]
            true_tags = [item['ner_tags'] for item in test_subset]
            visualizer.plot_confusion_matrix(
                true_tags,
                llm_predictions,
                label_names,
                title=f"LLM混淆矩阵({llm_mode_title})",
                save_name=f"llm_confusion_matrix{llm_mode_suffix}.png"
            )
        
        if bert_results and llm_results:
            visualizer.plot_results_comparison(
                bert_results,
                llm_results,
                title="BERT vs LLM 模型对比",
                save_name="model_comparison.png"
            )
    
    print("\n" + "=" * 60)
    print("处理完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
