"""
BERT模型训练器模块
"""
import os
from typing import List, Dict, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm

from ..model import BertCrfForTokenClassification
from ..dataset import NerDataset


class BertTrainer:
    """
    BERT模型训练器，用于BERT+CRF模型的训练
    """
    
    def __init__(self, model_name: str = 'bert-base-chinese',
                 num_labels: int = 7, use_crf: bool = True,
                 device: Optional[str] = None):
        """
        初始化训练器
        
        Args:
            model_name: BERT模型名称
            num_labels: 标签数量
            use_crf: 是否使用CRF
            device: 设备
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.use_crf = use_crf
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model = None
        self.tokenizer = None
    
    def load_model(self):
        """
        加载模型
        """
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        self.model = BertCrfForTokenClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels
        )
        
        self.model.to(self.device)
    
    def train(self, train_data: List[Dict], val_data: List[Dict],
              tag2id: Dict[str, int], output_dir: str = './outputs',
              num_train_epochs: int = 3, batch_size: int = 32,
              learning_rate: float = 2e-5, max_len: int = 128):
        """
        训练模型
        
        Args:
            train_data: 训练数据
            val_data: 验证数据
            tag2id: 标签到id的映射
            output_dir: 输出目录
            num_train_epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            max_len: 最大序列长度
        """
        if self.model is None:
            self.load_model()
        
        train_dataset = NerDataset(train_data, self.tokenizer, tag2id, max_len)
        val_dataset = NerDataset(val_data, self.tokenizer, tag2id, max_len)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * num_train_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=500,
            num_training_steps=total_steps
        )
        
        best_val_loss = float('inf')
        
        for epoch in range(num_train_epochs):
            print(f"\nEpoch {epoch + 1}/{num_train_epochs}")
            print("-" * 30)
            
            self.model.train()
            total_loss = 0.0
            
            progress_bar = tqdm(train_loader, desc=f"Training")
            for batch in progress_bar:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                optimizer.zero_grad()
                
                outputs = self.model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    token_type_ids=batch['token_type_ids'],
                    labels=batch['labels'],
                    use_crf=self.use_crf
                )
                
                if isinstance(outputs, dict):
                    loss = outputs['loss']
                else:
                    loss = outputs[0]
                
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_train_loss = total_loss / len(train_loader)
            print(f"Training loss: {avg_train_loss:.4f}")
            
            val_loss = self._validate(val_loader)
            print(f"Validation loss: {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_model(output_dir)
                print(f"Best model saved!")
        
        return self.model
    
    def _validate(self, val_loader: DataLoader) -> float:
        """
        验证
        
        Args:
            val_loader: 验证数据加载器
            
        Returns:
            验证损失
        """
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                outputs = self.model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    token_type_ids=batch['token_type_ids'],
                    labels=batch['labels'],
                    use_crf=self.use_crf
                )
                
                if isinstance(outputs, dict):
                    loss = outputs['loss']
                else:
                    loss = outputs[0]
                
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def save_model(self, save_dir: str):
        """
        保存模型
        
        Args:
            save_dir: 保存目录
        """
        if self.model is not None:
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            self.model.save_pretrained(save_dir)
            self.tokenizer.save_pretrained(save_dir)
            print(f"模型已保存到 {save_dir}")
    
    def load_from_checkpoint(self, checkpoint_dir: str):
        """
        从checkpoint加载模型
        
        Args:
            checkpoint_dir: checkpoint目录
        """
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_dir)
        self.model = BertCrfForTokenClassification.from_pretrained(
            checkpoint_dir,
            num_labels=self.num_labels
        )
        self.model.to(self.device)
        print(f"模型已从 {checkpoint_dir} 加载")
