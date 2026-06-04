
import json
from typing import List, Dict


def load_data(file_path: str) -> List[Dict]:
    """
    加载序列标注数据集
    
    Args:
        file_path: 数据集文件路径 (JSON格式)
    
    Returns:
        包含 tokens 和 ner_tags 的数据列表
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def load_label_names(file_path: str) -> List[str]:
    """
    加载标签名称列表
    
    Args:
        file_path: 标签文件路径
    
    Returns:
        标签名称列表
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        label_names = json.load(f)
    return label_names


def get_tag2id(label_names: List[str]) -> Dict[str, int]:
    """
    将标签名称转换为id映射
    
    Args:
        label_names: 标签名称列表
    
    Returns:
        标签到id的映射字典
    """
    return {tag: idx for idx, tag in enumerate(label_names)}


def get_id2tag(label_names: List[str]) -> Dict[int, str]:
    """
    将id转换为标签名称映射
    
    Args:
        label_names: 标签名称列表
    
    Returns:
        id到标签的映射字典
    """
    return {idx: tag for idx, tag in enumerate(label_names)}
