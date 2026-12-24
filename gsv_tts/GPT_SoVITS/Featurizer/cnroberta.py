from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from ...Config import Config

try:
    import onnxruntime as ort
    HAS_ONNXRUNTIME = True
except ImportError:
    HAS_ONNXRUNTIME = False


class CNRobertaONNX(nn.Module):
    """
    CNRoberta INT8 Dynamic ONNX 推理实现
    专为 CPU 优化，比 PyTorch 快 1.6x，内存占用更低
    """
    
    def __init__(self, base_path, tts_config: Config):
        super().__init__()
        self.tts_config = tts_config
        self.base_path = Path(base_path) if isinstance(base_path, str) else base_path
        
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.base_path))
        self.session = None
        self._create_session()
    
    def _create_session(self):
        """创建 ONNX Runtime Session (CPU 优化)"""
        onnx_path = self.base_path / "cnroberta_int8_dynamic.onnx"
        
        if not onnx_path.exists():
            raise FileNotFoundError(f"INT8 ONNX 模型不存在: {onnx_path}")
        
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.enable_mem_pattern = True
        sess_options.enable_mem_reuse = True
        
        # CPU 线程优化
        import psutil
        cpu_count = psutil.cpu_count(logical=False) or 4
        sess_options.intra_op_num_threads = max(1, cpu_count)
        sess_options.inter_op_num_threads = max(1, cpu_count)
        
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        
        self.output_names = [out.name for out in self.session.get_outputs()]
    
    def forward(self, word2ph_list: List):
        with torch.no_grad():
            texts = ["".join(word2ph["word"]) for word2ph in word2ph_list]
            
            inputs = self.tokenizer(
                texts, 
                return_tensors="np", 
                padding=True, 
                truncation=True, 
                max_length=512
            )
            
            feed_dict = {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            }
            
            outputs = self.session.run(self.output_names, feed_dict)
            hidden_states_np = outputs[0]
            
            # ONNX INT8 输出为 float32，转换为 torch tensor
            hidden_states = torch.from_numpy(hidden_states_np)
            
            batch_phone_features = []
            for i in range(len(texts)):
                mask = inputs["attention_mask"][i] == 1
                char_features = hidden_states[i][mask]
                char_features = char_features[1:-1, :]
                
                repeats = torch.tensor(word2ph_list[i]["ph"])
                phone_feature = torch.repeat_interleave(char_features, repeats, dim=0)
                
                batch_phone_features.append(phone_feature)

            return batch_phone_features
    
    def cleanup(self):
        """释放 ONNX Session 资源"""
        if self.session is not None:
            del self.session
            self.session = None


class CNRoberta(nn.Module):
    """
    CNRoberta 兼容接口
    - GPU: 使用 PyTorch 模型 (CUDA 加速)
    - CPU: 使用 INT8 Dynamic ONNX (更快、更省内存)
    """

    def __init__(self, base_path, tts_config: Config):
        super().__init__()
        self.base_path = Path(base_path)
        self.tts_config = tts_config
        self.use_onnx = (
            tts_config.device.type == "cpu"
            and HAS_ONNXRUNTIME
            and (self.base_path / "cnroberta_int8_dynamic.onnx").is_file()
        )
        self.model = None
        if self.use_onnx:
            self.model = CNRobertaONNX(self.base_path, tts_config)
            return

        self.tokenizer = AutoTokenizer.from_pretrained(self.base_path)
        # 原模型取 hidden_states[-3]，无需最后两层、池化层和词表预测头。
        model = AutoModel.from_pretrained(self.base_path, add_pooling_layer=False)
        model.encoder.layer = model.encoder.layer[:-2]
        model.config.num_hidden_layers = len(model.encoder.layer)
        self.bert_model = model.eval().to(tts_config.device, tts_config.dtype)

    @torch.no_grad()
    def forward(self, word2ph_list: List):
        if not word2ph_list:
            return []
        if self.use_onnx:
            return self.model(word2ph_list)

        texts = ["".join(item["word"]) for item in word2ph_list]
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")

        # 在 CPU 上展开音素索引，跳过 CLS 和 SEP，避免 GPU 动态确定输出长度。
        lengths = inputs.attention_mask.sum(dim=1).tolist()
        indices = [np.repeat(np.arange(1, n - 1), item["ph"]) for n, item in zip(lengths, word2ph_list)]

        model = self.bert_model
        if min(lengths) == inputs.input_ids.size(1):
            # 等长输入无填充，直接运行编码器，省去掩码构造与检查。
            embeddings = model.embeddings(input_ids=inputs.input_ids.to(model.device))
            hidden = model.encoder(embeddings, return_dict=False)[0]
        else:
            hidden = model(**inputs.to(model.device)).last_hidden_state

        return [row.index_select(0, torch.from_numpy(idx).to(row.device)) for row, idx in zip(hidden, indices)]
