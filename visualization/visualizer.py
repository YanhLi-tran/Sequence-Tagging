
import os
from typing import List, Dict, Optional
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from collections import Counter
from sklearn.metrics import confusion_matrix
import seaborn as sns

matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class Visualizer:
    """
    可视化工具类
    """
    
    def __init__(self, output_dir: str = './outputs/figures'):
        """
        初始化可视化工具
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    def plot_data_statistics(self, stats: Dict, title: str = "数据集统计",
                             save_name: str = "data_stats.png"):
        """
        绘制数据集统计图表
        
        Args:
            stats: 统计信息
            title: 图表标题
            save_name: 保存文件名
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(title, fontsize=16)
        
        tag_dist = stats['tag_distribution']
        labels = list(tag_dist.keys())
        values = list(tag_dist.values())
        
        axes[0, 0].bar(labels, values, color='steelblue')
        axes[0, 0].set_title('标签分布')
        axes[0, 0].set_xlabel('标签')
        axes[0, 0].set_ylabel('数量')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        entity_dist = stats['entity_distribution']
        entity_types = list(entity_dist.keys())
        entity_values = list(entity_dist.values())
        
        axes[0, 1].bar(entity_types, entity_values, color='coral')
        axes[0, 1].set_title('实体类型分布')
        axes[0, 1].set_xlabel('实体类型')
        axes[0, 1].set_ylabel('数量')
        
        sentence_lengths = stats['sentence_lengths']
        axes[1, 0].hist(sentence_lengths, bins=30, color='lightgreen', edgecolor='black')
        axes[1, 0].set_title('句子长度分布')
        axes[1, 0].set_xlabel('句子长度')
        axes[1, 0].set_ylabel('数量')
        
        axes[1, 1].pie(
            entity_values,
            labels=entity_types,
            autopct='%1.1f%%',
            startangle=90,
            colors=['lightcoral', 'gold', 'lightskyblue']
        )
        axes[1, 1].set_title('实体类型占比')
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"图表已保存到 {save_path}")
    
    def plot_results_comparison(self, bert_results: Dict, llm_results: Dict,
                                title: str = "模型对比", save_name: str = "comparison.png"):
        """
        绘制BERT和LLM模型结果对比图
        
        Args:
            bert_results: BERT结果
            llm_results: LLM结果
            title: 图表标题
            save_name: 保存文件名
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(title, fontsize=16)
        
        bert_span = bert_results['span_level']
        llm_span = llm_results['span_level']
        
        metrics = ['precision', 'recall', 'f1']
        bert_values = [bert_span[m] for m in metrics]
        llm_values = [llm_span[m] for m in metrics]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, bert_values, width, label='BERT', color='steelblue')
        axes[0, 0].bar(x + width/2, llm_values, width, label='LLM', color='coral')
        axes[0, 0].set_xlabel('指标')
        axes[0, 0].set_ylabel('分数')
        axes[0, 0].set_title('总体 Span-Level 指标对比')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(['Precision', 'Recall', 'F1'])
        axes[0, 0].legend()
        axes[0, 0].set_ylim([0, 1])
        
        entity_types = set()
        if 'per_type' in bert_span:
            entity_types.update(bert_span['per_type'].keys())
        if 'per_type' in llm_span:
            entity_types.update(llm_span['per_type'].keys())
        entity_types = sorted(list(entity_types))
        
        if entity_types:
            bert_f1 = [bert_span['per_type'].get(t, {}).get('f1', 0) for t in entity_types]
            llm_f1 = [llm_span['per_type'].get(t, {}).get('f1', 0) for t in entity_types]
            
            x_entity = np.arange(len(entity_types))
            axes[0, 1].bar(x_entity - width/2, bert_f1, width, label='BERT', color='steelblue')
            axes[0, 1].bar(x_entity + width/2, llm_f1, width, label='LLM', color='coral')
            axes[0, 1].set_xlabel('实体类型')
            axes[0, 1].set_ylabel('F1')
            axes[0, 1].set_title('各实体类型 F1 对比')
            axes[0, 1].set_xticks(x_entity)
            axes[0, 1].set_xticklabels(entity_types)
            axes[0, 1].legend()
            axes[0, 1].set_ylim([0, 1])
        
        bert_tp = bert_span.get('true_positives', 0)
        bert_fp = bert_span.get('false_positives', 0)
        bert_fn = bert_span.get('false_negatives', 0)
        
        llm_tp = llm_span.get('true_positives', 0)
        llm_fp = llm_span.get('false_positives', 0)
        llm_fn = llm_span.get('false_negatives', 0)
        
        counts = ['TP', 'FP', 'FN']
        bert_counts = [bert_tp, bert_fp, bert_fn]
        llm_counts = [llm_tp, llm_fp, llm_fn]
        
        x_count = np.arange(len(counts))
        axes[1, 0].bar(x_count - width/2, bert_counts, width, label='BERT', color='steelblue')
        axes[1, 0].bar(x_count + width/2, llm_counts, width, label='LLM', color='coral')
        axes[1, 0].set_xlabel('类型')
        axes[1, 0].set_ylabel('数量')
        axes[1, 0].set_title('TP/FP/FN 对比')
        axes[1, 0].set_xticks(x_count)
        axes[1, 0].set_xticklabels(counts)
        axes[1, 0].legend()
        
        if entity_types:
            bert_precisions = [bert_span['per_type'].get(t, {}).get('precision', 0) for t in entity_types]
            bert_recalls = [bert_span['per_type'].get(t, {}).get('recall', 0) for t in entity_types]
            llm_precisions = [llm_span['per_type'].get(t, {}).get('precision', 0) for t in entity_types]
            llm_recalls = [llm_span['per_type'].get(t, {}).get('recall', 0) for t in entity_types]
            
            axes[1, 1].scatter(bert_precisions, bert_recalls, c='steelblue', s=100, alpha=0.7, label='BERT')
            axes[1, 1].scatter(llm_precisions, llm_recalls, c='coral', s=100, alpha=0.7, label='LLM')
            
            for i, t in enumerate(entity_types):
                axes[1, 1].annotate(t, (bert_precisions[i], bert_recalls[i]))
                axes[1, 1].annotate(t, (llm_precisions[i], llm_recalls[i]))
            
            axes[1, 1].set_xlabel('Precision')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].set_title('Precision-Recall 散点图')
            axes[1, 1].legend()
            axes[1, 1].set_xlim([0, 1])
            axes[1, 1].set_ylim([0, 1])
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"图表已保存到 {save_path}")
    
    def plot_prediction_stats(self, predictions: List[List[str]],
                              title: str = "预测结果统计",
                              save_name: str = "prediction_stats.png"):
        """
        绘制预测结果统计图表
        
        Args:
            predictions: 预测结果
            title: 图表标题
            save_name: 保存文件名
        """
        all_tags = []
        for pred in predictions:
            all_tags.extend(pred)
        
        tag_counter = Counter(all_tags)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        labels = list(tag_counter.keys())
        values = list(tag_counter.values())
        
        ax1.bar(labels, values, color='purple')
        ax1.set_title('预测标签分布')
        ax1.set_xlabel('标签')
        ax1.set_ylabel('数量')
        ax1.tick_params(axis='x', rotation=45)
        
        entity_counts = Counter()
        for pred in predictions:
            current = None
            for tag in pred:
                if tag.startswith('B-'):
                    if current:
                        entity_counts[current] += 1
                    current = tag[2:]
                elif tag.startswith('I-') and current != tag[2:]:
                    if current:
                        entity_counts[current] += 1
                    current = tag[2:]
                elif tag == 'O' and current:
                    entity_counts[current] += 1
                    current = None
            if current:
                entity_counts[current] += 1
        
        if entity_counts:
            entity_labels = list(entity_counts.keys())
            entity_values = list(entity_counts.values())
            ax2.pie(entity_values, labels=entity_labels, autopct='%1.1f%%', startangle=90)
            ax2.set_title('预测实体类型占比')
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"图表已保存到 {save_path}")
    
    def plot_confusion_matrix(self, true_tags_list: List[List[str]], pred_tags_list: List[List[str]],
                               label_names: List[str], title: str = "混淆矩阵", save_name: str = "confusion_matrix.png"):
        """
        绘制混淆矩阵
        
        Args:
            true_tags_list: 真实标签列表
            pred_tags_list: 预测标签列表
            label_names: 标签名称列表
            title: 图表标题
            save_name: 保存文件名
        """
        all_true = []
        all_pred = []
        
        for true_tags, pred_tags in zip(true_tags_list, pred_tags_list):
            min_len = min(len(true_tags), len(pred_tags))
            all_true.extend(true_tags[:min_len])
            all_pred.extend(pred_tags[:min_len])
        
        cm = confusion_matrix(all_true, all_pred, labels=label_names)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=label_names, 
                    yticklabels=label_names,
                    cbar_kws={'label': '数量'})
        
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
        plt.title(title, fontsize=14)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"混淆矩阵已保存到 {save_path}")
    
    def plot_training_history(self, train_losses: List[float], val_losses: List[float],
                              title: str = "训练历史", save_name: str = "training_history.png"):
        """
        绘制训练历史图
        
        Args:
            train_losses: 训练损失
            val_losses: 验证损失
            title: 图表标题
            save_name: 保存文件名
        """
        plt.figure(figsize=(10, 6))
        epochs = range(1, len(train_losses) + 1)
        
        plt.plot(epochs, train_losses, 'b-', label='训练损失')
        plt.plot(epochs, val_losses, 'r-', label='验证损失')
        
        plt.title(title)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"图表已保存到 {save_path}")

