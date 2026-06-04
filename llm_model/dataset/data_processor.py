
from typing import List, Dict, Tuple, Optional
from collections import Counter


class DataProcessor:
    """
    数据处理类，用于LLM模型的数据统计、处理和转换
    LLM使用字符级别的处理方式
    """
    
    def __init__(self, label_names: List[str]):
        """
        初始化数据处理器
        
        Args:
            label_names: 标签名称列表
        """
        self.label_names = label_names
        self.tag2id = {tag: idx for idx, tag in enumerate(label_names)}
        self.id2tag = {idx: tag for idx, tag in enumerate(label_names)}
    
    def get_statistics(self, data: List[Dict]) -> Dict:
        """
        获取数据集的统计信息
        
        Args:
            data: 数据集列表
        
        Returns:
            包含统计信息的字典
        """
        stats = {
            'total_samples': len(data),
            'total_tokens': 0,
            'tag_distribution': Counter(),
            'entity_distribution': Counter(),
            'sentence_lengths': [],
            'entity_types': {}
        }
        
        for sample in data:
            tokens = sample['tokens']
            tags = sample['ner_tags']
            stats['total_tokens'] += len(tokens)
            stats['sentence_lengths'].append(len(tokens))
            
            for tag in tags:
                stats['tag_distribution'][tag] += 1
            
            entities = self._extract_entities(tokens, tags)
            for entity_type, entity_text in entities:
                stats['entity_distribution'][entity_type] += 1
                if entity_type not in stats['entity_types']:
                    stats['entity_types'][entity_type] = []
                stats['entity_types'][entity_type].append(entity_text)
        
        return stats
    
    def _extract_entities(self, tokens: List[str], tags: List[str]) -> List[Tuple[str, str]]:
        """
        从tokens和tags中提取实体
        
        Args:
            tokens: token列表
            tags: 对应的标签列表
        
        Returns:
            实体列表，每个元素是(实体类型, 实体文本)的元组
        """
        entities = []
        current_entity = []
        current_type = None
        
        for token, tag in zip(tokens, tags):
            if tag.startswith('B-'):
                if current_entity:
                    entities.append((current_type, ''.join(current_entity)))
                current_entity = [token]
                current_type = tag[2:]
            elif tag.startswith('I-') and current_type == tag[2:]:
                current_entity.append(token)
            else:
                if current_entity:
                    entities.append((current_type, ''.join(current_entity)))
                    current_entity = []
                    current_type = None
        
        if current_entity:
            entities.append((current_type, ''.join(current_entity)))
        
        return entities
    
    def convert_tags_to_ids(self, tags: List[str]) -> List[int]:
        """
        将标签列表转换为id列表
        
        Args:
            tags: 标签列表
        
        Returns:
            id列表
        """
        return [self.tag2id[tag] for tag in tags]
    
    def convert_ids_to_tags(self, ids: List[int]) -> List[str]:
        """
        将id列表转换为标签列表
        
        Args:
            ids: id列表
        
        Returns:
            标签列表
        """
        return [self.id2tag[idx] for idx in ids]
    
    def split_train_val(self, data: List[Dict], val_ratio: float = 0.1, 
                        random_seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
        """
        将训练集分割为训练集和验证集
        
        Args:
            data: 原始训练数据
            val_ratio: 验证集比例
            random_seed: 随机种子
        
        Returns:
            (train_data, val_data) 元组
        """
        import random
        random.seed(random_seed)
        
        data_copy = data.copy()
        random.shuffle(data_copy)
        
        split_idx = int(len(data_copy) * (1 - val_ratio))
        train_data = data_copy[:split_idx]
        val_data = data_copy[split_idx:]
        
        return train_data, val_data
    
    def prepare_for_llm(self, data: List[Dict]) -> List[Dict]:
        """
        为LLM准备数据，将token列表转换为字符列表
        
        Args:
            data: 原始数据列表
        
        Returns:
            准备好的数据列表
        """
        prepared_data = []
        for item in data:
            tokens = item['tokens']
            tags = item['ner_tags']
            chars = list(''.join(tokens))
            char_tags = self._align_chars_to_tokens(tokens, tags)
            
            prepared_data.append({
                'chars': chars,
                'tokens': tokens,
                'ner_tags': char_tags,
                'original_tags': tags
            })
        
        return prepared_data
    
    def _align_chars_to_tokens(self, tokens: List[str], tags: List[str]) -> List[str]:
        """
        将token级别的标签对齐到字符级别
        
        Args:
            tokens: token列表
            tags: token级别的标签列表
        
        Returns:
            字符级别的标签列表
        """
        char_tags = []
        for token, tag in zip(tokens, tags):
            if len(token) == 1:
                char_tags.append(tag)
            else:
                char_tags.append(tag)
                for _ in range(len(token) - 1):
                    if tag.startswith('B-'):
                        char_tags.append('I-' + tag[2:])
                    else:
                        char_tags.append(tag)
        
        return char_tags
