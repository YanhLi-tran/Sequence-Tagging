
from typing import List, Dict, Tuple, Set
from collections import defaultdict


def compute_span_f1(true_tags_list: List[List[str]],
                    pred_tags_list: List[List[str]]) -> Dict:
    """
    计算Span-F1指标
    
    Args:
        true_tags_list: 真实标签列表
        pred_tags_list: 预测标签列表
    
    Returns:
        包含precision, recall, f1的字典
    """
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    
    true_spans_total = 0
    pred_spans_total = 0
    
    per_type_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
    
    for true_tags, pred_tags in zip(true_tags_list, pred_tags_list):
        true_spans = set(_extract_spans(true_tags))
        pred_spans = set(_extract_spans(pred_tags))
        
        true_spans_total += len(true_spans)
        pred_spans_total += len(pred_spans)
        
        for span in true_spans:
            if span in pred_spans:
                true_positives += 1
                per_type_stats[span[2]]['tp'] += 1
            else:
                false_negatives += 1
                per_type_stats[span[2]]['fn'] += 1
        
        for span in pred_spans:
            if span not in true_spans:
                false_positives += 1
                per_type_stats[span[2]]['fp'] += 1
    
    precision = true_positives / pred_spans_total if pred_spans_total > 0 else 0
    recall = true_positives / true_spans_total if true_spans_total > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    per_type_results = {}
    for entity_type, stats in per_type_stats.items():
        tp = stats['tp']
        fp = stats['fp']
        fn = stats['fn']
        
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        
        per_type_results[entity_type] = {
            'precision': p,
            'recall': r,
            'f1': f,
            'tp': tp,
            'fp': fp,
            'fn': fn
        }
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'per_type': per_type_results
    }


def _extract_spans(tags: List[str]) -> List[Tuple[int, int, str]]:
    """
    从标签序列中提取实体span
    
    Args:
        tags: 标签序列
    
    Returns:
        span列表，每个span是(start, end, type)
    """
    spans = []
    current_start = None
    current_type = None
    
    for i, tag in enumerate(tags):
        if tag.startswith('B-'):
            if current_start is not None:
                spans.append((current_start, i, current_type))
            current_start = i
            current_type = tag[2:]
        elif tag.startswith('I-'):
            if current_start is None:
                current_start = i
                current_type = tag[2:]
            elif current_type != tag[2:]:
                spans.append((current_start, i, current_type))
                current_start = i
                current_type = tag[2:]
        else:
            if current_start is not None:
                spans.append((current_start, i, current_type))
                current_start = None
                current_type = None
    
    if current_start is not None:
        spans.append((current_start, len(tags), current_type))
    
    return spans


def compute_token_f1(true_tags_list: List[List[str]],
                     pred_tags_list: List[List[str]]) -> Dict:
    """
    计算Token级别的F1指标
    
    Args:
        true_tags_list: 真实标签列表
        pred_tags_list: 预测标签列表
    
    Returns:
        包含precision, recall, f1的字典
    """
    from sklearn.metrics import classification_report
    
    all_true = []
    all_pred = []
    
    for true_tags, pred_tags in zip(true_tags_list, pred_tags_list):
        min_len = min(len(true_tags), len(pred_tags))
        all_true.extend(true_tags[:min_len])
        all_pred.extend(pred_tags[:min_len])
    
    report = classification_report(all_true, all_pred, output_dict=True, zero_division=0)
    
    return report


class Evaluator:
    """
    评估器类，用于评估LLM模型的预测结果
    """
    
    def __init__(self, label_names: List[str]):
        """
        初始化评估器
        
        Args:
            label_names: 标签名称列表
        """
        self.label_names = label_names
    
    def evaluate(self, true_tags_list: List[List[str]],
                 pred_tags_list: List[List[str]]) -> Dict:
        """
        评估预测结果
        
        Args:
            true_tags_list: 真实标签列表
            pred_tags_list: 预测标签列表
        
        Returns:
            评估结果字典
        """
        span_results = compute_span_f1(true_tags_list, pred_tags_list)
        token_results = compute_token_f1(true_tags_list, pred_tags_list)
        
        return {
            'span_level': span_results,
            'token_level': token_results
        }
    
    def print_results(self, results: Dict):
        """
        打印评估结果
        
        Args:
            results: 评估结果
        """
        print("=" * 60)
        print("Span-Level Evaluation Results (LLM)")
        print("=" * 60)
        
        span = results['span_level']
        print(f"Precision: {span['precision']:.4f}")
        print(f"Recall:    {span['recall']:.4f}")
        print(f"F1:        {span['f1']:.4f}")
        print(f"TP: {span['true_positives']}, FP: {span['false_positives']}, FN: {span['false_negatives']}")
        
        print("\nPer-type results:")
        for entity_type, stats in span['per_type'].items():
            print(f"  {entity_type}:")
            print(f"    Precision: {stats['precision']:.4f}")
            print(f"    Recall:    {stats['recall']:.4f}")
            print(f"    F1:        {stats['f1']:.4f}")
            print(f"    TP: {stats['tp']}, FP: {stats['fp']}, FN: {stats['fn']}")
        
        print("\n" + "=" * 60)
        print("Token-Level Evaluation Results (LLM)")
        print("=" * 60)
        token = results['token_level']
        for label, metrics in token.items():
            if label not in ['micro avg', 'macro avg', 'weighted avg', 'accuracy']:
                print(f"{label}:")
                print(f"  Precision: {metrics['precision']:.4f}")
                print(f"  Recall:    {metrics['recall']:.4f}")
                print(f"  F1:        {metrics.get('f1', metrics.get('f1-score', 0)):.4f}")
                print(f"  Support:   {metrics['support']}")
