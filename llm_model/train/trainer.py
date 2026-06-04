"""
LLM 训练器 - 支持 API 模式和 LoRA 微调
"""
from typing import List, Dict, Optional
import json
import os

from ..model.llm_api import (
    build_messages,
    build_training_sample,
    parse_json_response,
    entities_to_bio_tags,
    ner_tags_to_entities,
    SYSTEM_PROMPT,
)

try:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
    from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
    from datasets import Dataset
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


class LLMTrainer:
    """LLM 训练器（API 模式）"""
    
    def __init__(self, api_key: str, model_name: str = "deepseek-chat",
                 base_url: str = "https://api.deepseek.com",
                 temperature: float = 0.0, max_tokens: int = 512,
                 mode: str = "zero_shot"):
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.mode = mode
    
    def train(self, train_data: List[Dict], val_data: List[Dict] = None,
              output_dir: str = './outputs', **kwargs):
        """API 模式下无需训练"""
        print(f"LLM API 模式已配置（mode: {self.mode}）")
        print(f"训练集大小: {len(train_data)}")
        if val_data:
            print(f"验证集大小: {len(val_data)}")
        return {"status": "configured"}
    
    def predict(self, data_list: List[Dict], mode: str = None,
                examples: List[Dict] = None) -> List[List[str]]:
        """批量预测"""
        from ..model.llm_api import DeepSeekAPIModel
        
        current_mode = mode if mode else self.mode
        model = DeepSeekAPIModel(
            api_key=self.api_key,
            base_url=self.base_url,
            model_name=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        
        return model.batch_predict(data_list, current_mode, examples)
    
    def save_model(self, save_dir: str):
        """保存配置"""
        os.makedirs(save_dir, exist_ok=True)
        config = {
            'api_key': self.api_key,
            'model_name': self.model_name,
            'base_url': self.base_url,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'mode': self.mode
        }
        with open(os.path.join(save_dir, 'llm_config.json'), 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"LLM 配置已保存到 {save_dir}")
    
    def load_from_checkpoint(self, checkpoint_dir: str):
        """加载配置"""
        config_path = os.path.join(checkpoint_dir, 'llm_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            self.api_key = config.get('api_key', self.api_key)
            self.model_name = config.get('model_name', self.model_name)
            self.base_url = config.get('base_url', self.base_url)
            self.temperature = config.get('temperature', self.temperature)
            self.max_tokens = config.get('max_tokens', self.max_tokens)
            self.mode = config.get('mode', self.mode)
            print(f"LLM 配置已从 {checkpoint_dir} 加载")


class Qwen2LoRATrainer:
    """Qwen2 LoRA 微调训练器"""
    
    def __init__(self, model_path: str, mode: str = "sft_lora",
                 lora_rank: int = 8, lora_alpha: int = 16,
                 lora_dropout: float = 0.05, device: str = None):
        if not PEFT_AVAILABLE:
            raise ImportError("需要安装 peft, transformers, datasets, torch")
        
        self.model_path = model_path
        self.mode = mode
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = None
        self.tokenizer = None
    
    def load_model(self, use_lora: bool = False):
        """加载模型"""
        from transformers import AutoTokenizer, AutoModelForCausalLM

        print(f"加载 Qwen2 基础模型: {self.model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype="float16",
        )
        if self.device.startswith('cuda'):
            self.model = self.model.to(self.device)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"模型加载完成，显存占用: {round(torch.cuda.memory_allocated(0) / 1024**2, 1)} MB")

        if use_lora:
            self._setup_lora()
    
    def _setup_lora(self):
        """设置 LoRA"""
        print(f"设置 LoRA: rank={self.lora_rank}, alpha={self.lora_alpha}, dropout={self.lora_dropout}")
        
        lora_config = LoraConfig(
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        self.model = prepare_model_for_kbit_training(self.model)
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
    
    def _prepare_dataset(self, data: List[Dict], max_len: int = 256):
        """准备训练数据集"""
        all_input_ids = []
        all_labels = []
        
        for item in data:
            tokens = item['tokens']
            tags = item['ner_tags']
            text = "".join(tokens)
            
            # 将 BIO 标签转换为 JSON 实体列表
            entities = ner_tags_to_entities(tokens, tags)
            entities_json = json.dumps({"entities": entities}, ensure_ascii=False)
            
            # 构建训练样本
            sample = build_training_sample(text, entities_json, self.tokenizer)
            
            # 截断
            input_ids = sample["input_ids"][:max_len]
            labels = sample["labels"][:max_len]
            
            all_input_ids.append(input_ids)
            all_labels.append(labels)
        
        # 创建数据集
        dataset = Dataset.from_dict({
            "input_ids": all_input_ids,
            "labels": all_labels,
        })
        
        return dataset
    
    def train(self, train_data: List[Dict], val_data: List[Dict] = None,
              output_dir: str = './outputs', num_train_epochs: int = 3,
              batch_size: int = 4, learning_rate: float = 2e-4,
              max_len: int = 256):
        """训练"""
        if self.model is None:
            self.load_model(use_lora=True)
        
        print("准备训练数据...")
        train_dataset = self._prepare_dataset(train_data, max_len)
        val_dataset = self._prepare_dataset(val_data, max_len) if val_data else None
        
        training_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=num_train_epochs,
            learning_rate=learning_rate,
            logging_steps=10,
            save_strategy="epoch",
            eval_strategy="epoch" if val_dataset else "no",
            save_total_limit=1,
            load_best_model_at_end=True if val_dataset else False,
            fp16=True,
            gradient_accumulation_steps=4,
            report_to="none"
        )
        
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            padding="max_length",
            max_length=max_len,
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
        )
        
        print("开始 LoRA 微调...")
        trainer.train()
        
        self.save_model(output_dir)
    
    def predict(self, data_list: List[Dict], mode: Optional[str] = None,
                examples: Optional[List[Dict]] = None) -> List[List[str]]:
        """批量预测"""
        if self.model is None:
            self.load_model(use_lora=False)

        all_predictions = []
        total = len(data_list)
        current_mode = mode or self.mode

        for i, data in enumerate(data_list, 1):
            print(f"处理 {i}/{total}")
            tokens = data["tokens"]
            text = "".join(tokens)

            # 构建消息
            messages = build_messages(text, current_mode, examples)

            # Qwen2 手动构建对话格式
            prompt_parts = []
            for msg in messages:
                role = msg["role"]
                content = msg["content"]
                prompt_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
            prompt_parts.append("<|im_start|>assistant")
            prompt_text = "\n".join(prompt_parts)

            inputs = self.tokenizer(prompt_text, return_tensors="pt")
            if self.device.startswith('cuda'):
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            # 解码新生成的部分
            input_len = inputs["input_ids"].shape[1]
            new_tokens = outputs[0][input_len:]
            response = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            response = response.replace("<|im_end|>", "").strip()

            # 清理显存
            del inputs, outputs, new_tokens
            if self.device.startswith('cuda'):
                torch.cuda.empty_cache()

            # 解析 JSON 并转换为 BIO 标签
            entities = parse_json_response(text, response)
            tags = entities_to_bio_tags(tokens, entities)

            all_predictions.append(tags)

            # 每 10 条清理一次显存
            if i % 10 == 0 and self.device.startswith('cuda'):
                torch.cuda.empty_cache()

        return all_predictions
    
    def save_model(self, save_dir: str):
        """保存模型"""
        os.makedirs(save_dir, exist_ok=True)
        
        if hasattr(self.model, 'save_pretrained'):
            self.model.save_pretrained(os.path.join(save_dir, 'lora'))
            print(f"LoRA 参数已保存到 {os.path.join(save_dir, 'lora')}")
        
        config = {
            'model_path': self.model_path,
            'mode': self.mode,
            'lora_rank': self.lora_rank,
            'lora_alpha': self.lora_alpha,
            'lora_dropout': self.lora_dropout
        }
        
        with open(os.path.join(save_dir, 'llm_lora_config.json'), 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        print(f"LoRA 配置已保存到 {save_dir}")
    
    def load_from_checkpoint(self, checkpoint_dir: str):
        """加载 checkpoint"""
        from transformers import AutoTokenizer, AutoModelForCausalLM

        # 加载配置
        config_path = os.path.join(checkpoint_dir, 'llm_lora_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            self.model_path = config.get('model_path', self.model_path)
            self.mode = config.get('mode', self.mode)
            self.lora_rank = config.get('lora_rank', self.lora_rank)
            self.lora_alpha = config.get('lora_alpha', self.lora_alpha)
            self.lora_dropout = config.get('lora_dropout', self.lora_dropout)

        # 加载基础模型
        print(f"加载 Qwen2 基础模型: {self.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype="float16",
        )
        if self.device.startswith('cuda'):
            self.model = self.model.to(self.device)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载 LoRA 权重
        lora_path = os.path.join(checkpoint_dir, 'lora')
        if os.path.exists(lora_path):
            from peft import PeftModel
            print(f"加载 LoRA 权重: {lora_path}")
            self.model = PeftModel.from_pretrained(self.model, lora_path)
            print("LoRA 权重加载完成")
        else:
            print(f"警告: LoRA 权重目录不存在: {lora_path}")

        print(f"模型加载完成，显存占用: {round(torch.cuda.memory_allocated(0) / 1024**2, 1)} MB")
