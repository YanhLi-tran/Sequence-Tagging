
import torch
import torch.nn as nn
from transformers import BertForTokenClassification, BertPreTrainedModel, BertModel
from typing import Optional, List, Tuple, Dict
from .crf import CRF


class BertCrfForTokenClassification(BertPreTrainedModel):
    """
    BERT + CRF 用于序列标注的模型
    """
    
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        
        self.bert = BertModel(config, add_pooling_layer=False)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.crf = CRF(num_tags=config.num_labels, batch_first=True)
        
        self.post_init()
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        use_crf: bool = True,
    ):
        """
        前向传播
        
        Args:
            input_ids: 输入id
            attention_mask: 注意力掩码
            token_type_ids: token类型id
            labels: 真实标签
            use_crf: 是否使用CRF
        
        Returns:
            模型输出
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)
        
        loss = None
        if labels is not None:
            if use_crf:
                loss = self.crf(emissions=logits, tags=labels, mask=attention_mask.bool())
            else:
                loss_fct = nn.CrossEntropyLoss()
                if attention_mask is not None:
                    active_loss = attention_mask.view(-1) == 1
                    active_logits = logits.view(-1, self.num_labels)
                    active_labels = torch.where(
                        active_loss, labels.view(-1), torch.tensor(loss_fct.ignore_index).type_as(labels)
                    )
                    loss = loss_fct(active_logits, active_labels)
                else:
                    loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        
        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output
        
        return {
            'loss': loss,
            'logits': logits,
            'hidden_states': outputs.hidden_states,
            'attentions': outputs.attentions,
        }
    
    def predict(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                use_crf: bool = True) -> List[List[int]]:
        """
        预测标签序列
        
        Args:
            input_ids: 输入id
            attention_mask: 注意力掩码
            use_crf: 是否使用CRF解码
        
        Returns:
            预测的标签序列
        """
        with torch.no_grad():
            outputs = self.bert(input_ids, attention_mask=attention_mask)
            sequence_output = outputs[0]
            sequence_output = self.dropout(sequence_output)
            logits = self.classifier(sequence_output)
            
            if use_crf:
                predictions = self.crf.decode(emissions=logits, mask=attention_mask.bool())
            else:
                predictions = torch.argmax(logits, dim=-1).tolist()
                
                if attention_mask is not None:
                    mask_list = attention_mask.tolist()
                    predictions = [
                        [pred for pred, mask in zip(pred_seq, mask_seq) if mask]
                        for pred_seq, mask_seq in zip(predictions, mask_list)
                    ]
        
        return predictions
