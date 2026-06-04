"""
NER数据集类
"""
import torch
from torch.utils.data import Dataset
from typing import List, Dict


class NerDataset(Dataset):
    """
    NER数据集，用于加载和处理数据
    """
    
    def __init__(self, data: List[Dict], tokenizer, tag2id: Dict[str, int], max_len: int = 128):
        """
        初始化数据集
        
        Args:
            data: 数据列表
            tokenizer: 分词器
            tag2id: 标签到id的映射
            max_len: 最大序列长度
        """
        self.data = data
        self.tokenizer = tokenizer
        self.tag2id = tag2id
        self.max_len = max_len
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx]
        tokens = item['tokens']
        tags = item['ner_tags']
        
        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        label_ids = [-100] * self.max_len
        word_ids = encoding.word_ids()
        
        for i, word_idx in enumerate(word_ids):
            if word_idx is not None and word_idx < len(tags):
                label_ids[i] = self.tag2id.get(tags[word_idx], 0)
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'token_type_ids': encoding.get('token_type_ids', torch.zeros_like(encoding['input_ids'])).squeeze(),
            'labels': torch.tensor(label_ids, dtype=torch.long)
        }
