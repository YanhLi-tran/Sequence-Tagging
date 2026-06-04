"""
LLM NER 模块 - 支持 DeepSeek API 和本地 Qwen2 模型
采用标准的 system/user/assistant 对话格式
"""
import json
import time
import re
from typing import List, Dict, Optional
import requests


try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# System Prompt（所有模式共用）
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """你是一个命名实体识别（NER）专家，专门处理中文文本。
请从用户输入的文本中识别以下3类实体，并以 JSON 格式输出结果：
- PER: 人名
- ORG: 组织机构名
- LOC: 地点/地名

输出格式（严格遵守，不要包含其他文字）：
{"entities": [{"text": "实体文本", "type": "实体类型"}]}

如果没有实体，输出：{"entities": []}"""


# Few-shot 示例（内置3个高质量示例）
FEW_SHOT_EXAMPLES = [
    {
        "text": "浙商银行企业信贷部叶老桂博士则从另一个角度举了个例子",
        "output": '{"entities": [{"text": "浙商银行", "type": "ORG"}, {"text": "叶老桂", "type": "PER"}]}'
    },
    {
        "text": "华为技术有限公司总裁任正非在深圳接受了媒体采访",
        "output": '{"entities": [{"text": "华为技术有限公司", "type": "ORG"}, {"text": "任正非", "type": "PER"}, {"text": "深圳", "type": "LOC"}]}'
    },
    {
        "text": "李明在北京大学学习了四年",
        "output": '{"entities": [{"text": "李明", "type": "PER"}, {"text": "北京大学", "type": "ORG"}]}'
    },
]


# ══════════════════════════════════════════════════════════════════════════════
# Prompt 构建函数
# ══════════════════════════════════════════════════════════════════════════════

def build_messages(text: str, mode: str = "zero_shot",
                   examples: Optional[List[Dict]] = None) -> List[Dict]:
    """
    构建对话消息列表（system/user/assistant 格式）
    
    Args:
        text: 待标注的文本
        mode: 模式 ("zero_shot", "few_shot", "sft_lora")
        examples: 自定义 few-shot 示例（可选）
    
    Returns:
        消息列表 [{"role": "system", ...}, {"role": "user", ...}, ...]
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    if mode == "few_shot":
        # Few-shot: 添加示例对话（user → assistant 交替）
        used_examples = examples if examples else FEW_SHOT_EXAMPLES
        for ex in used_examples:
            # 转换格式：tokens + ner_tags → text + output
            if "text" in ex:
                text_content = ex["text"]
                output_content = ex["output"]
            else:
                # 数据集格式：tokens (list) + ner_tags (list)
                tokens = ex.get("tokens", [])
                ner_tags = ex.get("ner_tags", [])
                text_content = "".join(tokens)
                # 将 BIO 标签转换为实体列表，再转为 JSON 字符串
                entities = bio_tags_to_entities(tokens, ner_tags)
                output_content = json.dumps({"entities": entities}, ensure_ascii=False)

            messages.append({"role": "user", "content": text_content})
            messages.append({"role": "assistant", "content": output_content})
    
    # 添加待预测的文本
    messages.append({"role": "user", "content": text})
    
    return messages


def build_training_sample(text: str, entities_json: str, tokenizer) -> Dict:
    """
    构建训练样本（用于 SFT-LoRA）
    
    Args:
        text: 原始文本
        entities_json: JSON 格式的实体列表
        tokenizer: 分词器
    
    Returns:
        包含 input_ids 和 labels 的字典
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    
    # Qwen2 手动构建对话格式
    prompt_parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            prompt_parts.append(f"<|im_start|>system\n{content}<|im_end|>")
        elif role == "user":
            prompt_parts.append(f"<|im_start|>user\n{content}<|im_end|>")
        elif role == "assistant":
            prompt_parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
    prompt_parts.append("<|im_start|>assistant")
    prompt_text = "\n".join(prompt_parts)
    
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    
    # response = JSON + EOS
    response_ids = tokenizer.encode(entities_json, add_special_tokens=False)
    response_ids.append(tokenizer.eos_token_id)
    
    # 拼接
    input_ids = prompt_ids + response_ids
    
    # loss mask: prompt 部分为 -100，只在 response 部分计算 loss
    labels = [-100] * len(prompt_ids) + response_ids
    
    return {
        "input_ids": input_ids,
        "labels": labels,
        "prompt_text": prompt_text,
        "response_text": entities_json,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 解析函数
# ══════════════════════════════════════════════════════════════════════════════

VALID_ENTITY_TYPES = {"PER", "ORG", "LOC"}


def parse_json_response(text: str, response_text: str) -> List[Dict]:
    """
    从 LLM 输出中解析 JSON 实体列表
    
    Args:
        text: 原始文本（用于定位实体位置）
        response_text: LLM 返回的文本
    
    Returns:
        实体列表 [{"text": "...", "type": "...", "start": ..., "end": ...}, ...]
    """
    # 提取 JSON 块
    json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if not json_match:
        return []
    
    try:
        obj = json.loads(json_match.group())
    except json.JSONDecodeError:
        return []
    
    entities = obj.get("entities", [])
    if not isinstance(entities, list):
        return []
    
    result = []
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        surface = str(ent.get("text", "")).strip()
        etype = str(ent.get("type", "")).strip().upper()
        
        if not surface or etype not in VALID_ENTITY_TYPES:
            continue
        
        # 在原文中定位实体位置
        idx = text.find(surface)
        if idx == -1:
            continue
        
        result.append({
            "text": surface,
            "type": etype,
            "start": idx,
            "end": idx + len(surface),
        })
    
    return result


def entities_to_bio_tags(tokens: List[str], entities: List[Dict]) -> List[str]:
    """
    将实体列表转换为 BIO 标签序列
    
    Args:
        tokens: 字符列表
        entities: 实体列表
    
    Returns:
        BIO 标签列表
    """
    tags = ["O"] * len(tokens)
    
    # 构建字符位置到 token 位置的映射
    char_pos = 0
    char_to_token = {}
    for i, token in enumerate(tokens):
        for j in range(len(token)):
            char_to_token[char_pos + j] = i
        char_pos += len(token)
    
    # 标注实体
    for ent in entities:
        start = ent["start"]
        end = ent["end"]
        etype = ent["type"]
        
        # 找到实体对应的 token 范围
        token_start = char_to_token.get(start)
        token_end = char_to_token.get(end - 1)
        
        if token_start is not None and token_end is not None:
            tags[token_start] = f"B-{etype}"
            for i in range(token_start + 1, token_end + 1):
                tags[i] = f"I-{etype}"
    
    return tags


def bio_tags_to_entities(tokens: List[str], tags: List[str]) -> List[Dict]:
    """
    将 BIO 标签序列转换为实体列表（用于 few-shot 示例）

    Args:
        tokens: 字符列表
        tags: BIO 标签列表

    Returns:
        实体列表 [{"text": "...", "type": "..."}, ...]
    """
    entities = []
    i = 0

    while i < len(tags):
        if tags[i].startswith("B-"):
            entity_type = tags[i][2:]
            entity_chars = [tokens[i]]
            j = i + 1

            while j < len(tags) and tags[j] == f"I-{entity_type}":
                entity_chars.append(tokens[j])
                j += 1

            entities.append({
                "text": "".join(entity_chars),
                "type": entity_type
            })
            i = j
        else:
            i += 1

    return entities


def ner_tags_to_entities(tokens: List[str], tags: List[str]) -> List[Dict]:
    """
    将 BIO 标签序列转换为实体列表（用于训练数据转换）
    
    Args:
        tokens: 字符列表
        tags: BIO 标签列表
    
    Returns:
        实体列表 [{"text": "...", "type": "..."}, ...]
    """
    entities = []
    char_offset = 0
    i = 0
    
    while i < len(tokens):
        if tags[i].startswith("B-"):
            etype = tags[i][2:]
            entity_tokens = [tokens[i]]
            start = char_offset
            j = i + 1
            
            while j < len(tokens) and tags[j].startswith("I-") and tags[j][2:] == etype:
                entity_tokens.append(tokens[j])
                j += 1
            
            entity_text = "".join(entity_tokens)
            entities.append({"text": entity_text, "type": etype})
            i = j
            char_offset = start + len(entity_text)
        else:
            char_offset += len(tokens[i])
            i += 1
    
    return entities


# ══════════════════════════════════════════════════════════════════════════════
# DeepSeek API 模型
# ══════════════════════════════════════════════════════════════════════════════

class DeepSeekAPIModel:
    """使用 DeepSeek API 进行 NER"""
    
    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com",
                 model_name: str = "deepseek-chat", temperature: float = 0.0,
                 max_tokens: int = 512):
        self.api_key = api_key
        self.base_url = base_url
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        })
    
    def _call_api(self, messages: List[Dict], max_retries: int = 3) -> str:
        """调用 API"""
        for attempt in range(max_retries):
            try:
                response = self.session.post(
                    f"{self.base_url}/chat/completions",
                    json={
                        "model": self.model_name,
                        "messages": messages,
                        "temperature": self.temperature,
                        "max_tokens": self.max_tokens,
                    },
                    timeout=120
                )
                response.raise_for_status()
                result = response.json()
                return result["choices"][0]["message"]["content"] or ""
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"API 调用失败，{2 ** attempt} 秒后重试...")
                    time.sleep(2 ** attempt)
                else:
                    raise
    
    def predict(self, text: str, mode: str = "zero_shot",
                examples: Optional[List[Dict]] = None) -> List[Dict]:
        """
        预测单条文本的实体
        
        Args:
            text: 待标注文本
            mode: 模式
            examples: few-shot 示例
        
        Returns:
            实体列表
        """
        messages = build_messages(text, mode, examples)
        response = self._call_api(messages)
        return parse_json_response(text, response)
    
    def predict_tags(self, tokens: List[str], mode: str = "zero_shot",
                     examples: Optional[List[Dict]] = None) -> List[str]:
        """
        预测 BIO 标签序列
        
        Args:
            tokens: 字符列表
            mode: 模式
            examples: few-shot 示例
        
        Returns:
            BIO 标签列表
        """
        text = "".join(tokens)
        entities = self.predict(text, mode, examples)
        return entities_to_bio_tags(tokens, entities)
    
    def batch_predict(self, data_list: List[Dict], mode: str = "zero_shot",
                      examples: Optional[List[Dict]] = None) -> List[List[str]]:
        """批量预测"""
        all_predictions = []
        total = len(data_list)
        
        for i, data in enumerate(data_list, 1):
            print(f"处理 {i}/{total}")
            tokens = data["tokens"]
            tags = self.predict_tags(tokens, mode, examples)
            all_predictions.append(tags)
            time.sleep(0.5)
        
        return all_predictions


# ══════════════════════════════════════════════════════════════════════════════
# Qwen2 本地模型
# ══════════════════════════════════════════════════════════════════════════════

class Qwen2LocalModel:
    """使用本地 Qwen2 模型进行 NER"""

    def __init__(self, model_path: str, device: str = None,
                 temperature: float = 0.0, max_tokens: int = 128):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("需要安装 transformers 和 torch")

        self.model_path = model_path
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.temperature = temperature
        self.max_tokens = max_tokens

        print(f"加载 Qwen2 模型: {model_path}")
        print(f"使用设备: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        # 直接加载到指定设备，不使用 device_map
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype="float16",
        )
        if self.device.startswith('cuda'):
            self.model = self.model.to(self.device)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"模型加载完成，显存占用: {round(torch.cuda.memory_allocated(0) / 1024**2, 1)} MB")

    def _generate(self, messages: List[Dict]) -> str:
        """生成回复"""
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
                max_new_tokens=self.max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # 只解码新生成的部分
        input_len = inputs["input_ids"].shape[1]
        new_tokens = outputs[0][input_len:]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        response = response.replace("<|im_end|>", "").strip()

        # 清理显存
        del inputs, outputs, new_tokens
        if self.device.startswith('cuda'):
            torch.cuda.empty_cache()

        return response

    def _predict_single(self, text: str, mode: str = "zero_shot",
                         examples: Optional[List[Dict]] = None) -> List[Dict]:
        """预测单条文本的实体"""
        messages = build_messages(text, mode, examples)
        response = self._generate(messages)
        return parse_json_response(text, response)

    def predict_tags(self, tokens: List[str], mode: str = "zero_shot",
                     examples: Optional[List[Dict]] = None) -> List[str]:
        """预测 BIO 标签序列"""
        text = "".join(tokens)
        entities = self._predict_single(text, mode, examples)
        return entities_to_bio_tags(tokens, entities)

    def predict(self, data_list: List[Dict], mode: str = "zero_shot",
                examples: Optional[List[Dict]] = None) -> List[List[str]]:
        """批量预测（与 LoRA Trainer 接口一致）"""
        all_predictions = []
        total = len(data_list)

        for i, data in enumerate(data_list, 1):
            print(f"处理 {i}/{total}")
            tokens = data["tokens"]
            tags = self.predict_tags(tokens, mode, examples)
            all_predictions.append(tags)

            # 每 10 条清理一次显存
            if i % 10 == 0 and self.device.startswith('cuda'):
                torch.cuda.empty_cache()

        return all_predictions
