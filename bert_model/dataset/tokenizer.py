
from typing import List, Dict, Tuple, Optional
from transformers import BertTokenizer


class Tokenizer:
    """
    分词器类，处理BERT分词
    """
    
    def __init__(self, model_name: str = 'bert-base-chinese'):
        """
        初始化BERT分词器
        
        Args:
            model_name: BERT模型名称
        """
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
    
    def tokenize(self, tokens: List[str]) -> Tuple[List[str], List[int]]:
        """
        对token列表进行分词，处理子词情况
        
        Args:
            tokens: 原始token列表
        
        Returns:
            (word_pieces, token_to_subword_map) 元组
        """
        word_pieces = []
        token_to_subword_map = []
        word_pieces.append('[CLS]')
        
        for token in tokens:
            subwords = self.tokenizer.tokenize(token)
            if not subwords:
                subwords = ['[UNK]']
            token_to_subword_map.append(len(word_pieces))
            word_pieces.extend(subwords)
        
        word_pieces.append('[SEP]')
        return word_pieces, token_to_subword_map
    
    def encode(self, tokens: List[str], max_length: Optional[int] = None, 
               padding: bool = True, truncation: bool = True) -> Dict:
        """
        将token列表编码为BERT输入格式
        
        Args:
            tokens: 原始token列表
            max_length: 最大长度
            padding: 是否填充
            truncation: 是否截断
        
        Returns:
            包含input_ids, attention_mask, token_type_ids的字典
        """
        return self.tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=max_length,
            padding='max_length' if padding else False,
            truncation=truncation,
            return_tensors='pt'
        )
    
    def align_labels(self, tags: List[str], token_to_subword_map: List[int], 
                     max_length: int, pad_token_label_id: int = -100) -> List[int]:
        """
        将原始标签对齐到子词级别
        
        Args:
            tags: 原始标签列表
            token_to_subword_map: token到子词的映射
            max_length: 最大长度
            pad_token_label_id: 填充标签的id
        
        Returns:
            对齐后的标签id列表
        """
        aligned_labels = [pad_token_label_id] * max_length
        
        for i, token_idx in enumerate(token_to_subword_map):
            if token_idx < max_length:
                aligned_labels[token_idx] = tags[i]
        
        return aligned_labels
    
    def get_vocab_size(self) -> int:
        """
        获取词表大小
        
        Returns:
            词表大小
        """
        return len(self.tokenizer.vocab)
