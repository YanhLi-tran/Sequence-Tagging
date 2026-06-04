import torch
import torch.nn as nn
from typing import List, Optional


class CRF(nn.Module):
    """
    条件随机场 (CRF) 层，用于序列标注
    """
    
    def __init__(self, num_tags: int, batch_first: bool = True):
        """
        初始化CRF层
        
        Args:
            num_tags: 标签数量
            batch_first: 数据维度是否batch_first
        """
        super().__init__()
        self.num_tags = num_tags
        self.batch_first = batch_first
        
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """
        初始化参数 - 使用较小的随机值避免数值问题
        """
        nn.init.normal_(self.start_transitions, 0.0, 0.01)
        nn.init.normal_(self.end_transitions, 0.0, 0.01)
        nn.init.normal_(self.transitions, 0.0, 0.01)
    
    def forward(self, emissions: torch.Tensor, tags: torch.Tensor,
                mask: Optional[torch.Tensor] = None, reduction: str = 'mean') -> torch.Tensor:
        """
        计算CRF的负对数似然损失
        
        Args:
            emissions: 发射概率，形状为 (batch_size, seq_len, num_tags)
            tags: 真实标签，形状为 (batch_size, seq_len)
            mask: 掩码张量，形状为 (batch_size, seq_len)
            reduction: 损失聚合方式 ('none', 'sum', 'mean', 'token_mean')
        
        Returns:
            负对数似然损失
        """
        if mask is None:
            mask = torch.ones_like(tags, dtype=torch.bool)
        
        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            tags = tags.transpose(0, 1)
            mask = mask.transpose(0, 1)
        
        # 数值稳定性：减去emissions的最大值
        emissions = emissions - emissions.max(dim=-1, keepdim=True)[0]
        
        numerator = self._compute_score(emissions, tags, mask)
        denominator = self._compute_normalizer(emissions, mask)
        llh = numerator - denominator
        
        if reduction == 'none':
            return -llh
        elif reduction == 'sum':
            return -llh.sum()
        elif reduction == 'mean':
            return -llh.mean()
        elif reduction == 'token_mean':
            return -llh.sum() / mask.float().sum()
        else:
            raise ValueError(f'Invalid reduction: {reduction}')
    
    def decode(self, emissions: torch.Tensor,
               mask: Optional[torch.Tensor] = None) -> List[List[int]]:
        """
        使用Viterbi算法解码最优标签序列
        
        Args:
            emissions: 发射概率，形状为 (batch_size, seq_len, num_tags)
            mask: 掩码张量，形状为 (batch_size, seq_len)
        
        Returns:
            解码后的标签序列列表
        """
        if mask is None:
            mask = emissions.new_ones(emissions.shape[:2], dtype=torch.bool)
        
        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            mask = mask.transpose(0, 1)
        
        # 数值稳定性处理
        emissions = emissions - emissions.max(dim=-1, keepdim=True)[0]
        
        return self._viterbi_decode(emissions, mask)
    
    def _compute_score(self, emissions: torch.Tensor, tags: torch.Tensor,
                       mask: torch.Tensor) -> torch.Tensor:
        """
        计算真实标签序列的得分
        """
        seq_length, batch_size = tags.shape
        mask = mask.float()
        
        valid_mask = (tags != -100).float()
        mask = mask * valid_mask
        
        valid_first = valid_mask[0] > 0
        valid_tags = torch.where(valid_mask[0] > 0, tags[0], 0)
        
        score = torch.zeros(batch_size, device=emissions.device)
        score[valid_first] = self.start_transitions[valid_tags[valid_first]]
        score[valid_first] += emissions[0, valid_first, valid_tags[valid_first]]
        
        for i in range(1, seq_length):
            current_valid = mask[i] > 0
            prev_valid = mask[i-1] > 0
            
            transition_mask = prev_valid & current_valid
            if transition_mask.any():
                score[transition_mask] += self.transitions[tags[i-1][transition_mask], tags[i][transition_mask]]
            
            if current_valid.any():
                valid_indices = torch.where(current_valid)[0]
                score[current_valid] += emissions[i, valid_indices, tags[i][current_valid]]
        
        seq_ends = mask.long().sum(dim=0) - 1
        seq_ends = torch.clamp(seq_ends, 0, seq_length - 1)
        
        valid_end_mask = mask[seq_ends, torch.arange(batch_size)] > 0
        last_tags = torch.where(valid_end_mask, tags[seq_ends, torch.arange(batch_size)], 0)
        
        score[valid_end_mask] += self.end_transitions[last_tags[valid_end_mask]]
        
        return score.clamp(min=-1e10, max=1e10)
    
    def _compute_normalizer(self, emissions: torch.Tensor,
                            mask: torch.Tensor) -> torch.Tensor:
        """
        计算配分函数 (对数空间)
        """
        seq_length = emissions.size(0)
        
        score = self.start_transitions + emissions[0]
        
        for i in range(1, seq_length):
            broadcast_score = score.unsqueeze(2)
            broadcast_emissions = emissions[i].unsqueeze(1)
            next_score = broadcast_score + self.transitions + broadcast_emissions
            next_score = torch.logsumexp(next_score, dim=1)
            score = torch.where(mask[i].unsqueeze(1), next_score, score)
        
        score += self.end_transitions
        return torch.logsumexp(score, dim=1).clamp(min=-1e10, max=1e10)
    
    def _viterbi_decode(self, emissions: torch.Tensor,
                        mask: torch.Tensor) -> List[List[int]]:
        """
        Viterbi解码算法
        """
        seq_length, batch_size = mask.shape
        
        score = self.start_transitions + emissions[0]
        history = []
        
        for i in range(1, seq_length):
            broadcast_score = score.unsqueeze(2)
            broadcast_emission = emissions[i].unsqueeze(1)
            next_score = broadcast_score + self.transitions + broadcast_emission
            next_score, indices = next_score.max(dim=1)
            score = torch.where(mask[i].unsqueeze(1), next_score, score)
            history.append(indices)
        
        score += self.end_transitions
        best_tags_list = []
        
        for idx in range(batch_size):
            best_last_tag = score[idx].argmax().item()
            best_tags = [best_last_tag]
            
            for hist in reversed(history):
                best_last_tag = hist[idx][best_last_tag].item()
                best_tags.append(best_last_tag)
            
            best_tags.reverse()
            seq_end = mask[:, idx].sum().item()
            best_tags = best_tags[:seq_end]
            best_tags_list.append(best_tags)
        
        return best_tags_list
