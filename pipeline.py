import os
import json
import logging
import re
import torch
import torch.nn as nn
import librosa
import numpy as np
import ast
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Any
import yt_dlp
# from faster_whisper import WhisperModel
from funasr import AutoModel
from pydub import AudioSegment
from transformers import (
    AutoProcessor, 
    Qwen2AudioForConditionalGeneration,
    AutoModelForAudioClassification, 
    AutoFeatureExtractor
)
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2PreTrainedModel, Wav2Vec2Model


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logging.getLogger("httpx").setLevel(logging.WARNING)



# 1. 专门针对 Audeering 模型的自定义回归头
class RegressionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        x = features
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x

# 2. 拼接底座与回归头的完整模型
class EmotionModel(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = RegressionHead(config)
        self.post_init()

    def forward(self, input_values, **kwargs):
        outputs = self.wav2vec2(input_values)
        hidden_states = outputs[0]
        # 对时间维度求均值，获取全局情感表征
        hidden_states = torch.mean(hidden_states, dim=1)
        logits = self.classifier(hidden_states)
        # 为了兼容 transformers 的输出格式，包装成类似 SequenceClassifierOutput 的结构
        from transformers.modeling_outputs import SequenceClassifierOutput
        return SequenceClassifierOutput(logits=logits)

# ==========================================
# 1. 核心解耦：打标器接口
# ==========================================
class BaseAudioLabeler(ABC):
    @abstractmethod
    def analyze_clip(self, audio_path: str, transcript: str) -> Dict[str, Any]:
        pass

# ==========================================
# 2. 混合专家打标器实现 (MoE Labeler)
# ==========================================
class MoEAudioLabeler(BaseAudioLabeler):
    def __init__(self, qwen_model_id: str = "Qwen/Qwen2-Audio-7B-Instruct"):
        """
        初始化多模型矩阵：Qwen2 (高阶语义) + Wav2Vec2 (V-A-D维度情感)
        """
        logging.info("开始初始化专家混合(MoE)特征提取矩阵...")
        
        # 硬件自适应
        if torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.float16
        elif torch.backends.mps.is_available():
            self.device = "mps"
            self.dtype = torch.float16
        else:
            self.device = "cpu"
            self.dtype = torch.float32

        logging.info(f"分配推理设备: {self.device} (精度: {self.dtype})")

        # [专家 A]: 初始化 V-A-D 维度情感模型
        vad_model_id = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
        logging.info(f"加载维度情感模型: {vad_model_id}...")
        self.vad_processor = AutoFeatureExtractor.from_pretrained(vad_model_id)
        self.vad_model = EmotionModel.from_pretrained(vad_model_id).to(self.device)
        self.vad_model.eval()

        # [专家 B]: 初始化 Qwen2-Audio
        logging.info(f"加载高阶语义大模型: {qwen_model_id}...")
        self.qwen_processor = AutoProcessor.from_pretrained(qwen_model_id)
        self.qwen_model = Qwen2AudioForConditionalGeneration.from_pretrained(
            qwen_model_id, 
            torch_dtype=self.dtype,
            device_map=self.device
        )
        self.qwen_model.eval()

    def _extract_dsp_features(self, y: np.ndarray, sr: int) -> Dict[str, Any]:
        """[专家 C]: 提取物理层客观声学特征"""
        rms = float(np.mean(librosa.feature.rms(y=y)))
        f0 = librosa.yin(y, fmin=50, fmax=500)
        pitch_variance = float(np.nanvar(f0))
        
        return {
            "length_sec": round(len(y) / sr, 2),
            "sample_rate": sr,
            "format": "wav",
            "pitch_variance": round(pitch_variance, 2),
            "energy_rms": round(rms, 4)
        }

    def _extract_vad(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        """[专家 A 工作]: 提取连续 V-A-D 浮点数"""
        inputs = self.vad_processor(y, sampling_rate=sr, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            logits = self.vad_model(**inputs).logits
            v, a, d = logits[0].cpu().tolist()
            
        return {
            "valence": round(v, 3),
            "arousal": round(a, 3),
            "dominance": round(d, 3)
        }

    def _run_qwen(self, audio_array: np.ndarray, audio_path: str, transcript: str) -> Dict[str, Any]:
        """[专家 B 工作]: 结合 ASR 文本，推理高阶语义标签"""
        prompt = (
            "你是一个专业的智能驾驶座舱行车安全分析师。请仔细聆听这段来自车内的音频。\n"
            f"这段音频的ASR转录文本是：'{transcript}'。\n"
            "请结合音频声学特征（如音量、语速、背景音）和文本语义，分析驾驶员状态。\n\n"
            "【字段填写规则】：\n"
            "1. gender: 只能输出 'male', 'female' 或 'unknown'。\n"
            "2. emotion_label: 必须严格从以下核心情绪库中选择一个英文单词：['anger', 'happiness', 'sadness', 'neutral', 'frustration', 'excitement', 'fear', 'surprise']。\n"
            "3. tone: 简短的驾驶员语气描述（如 'shouting', 'calm', 'trembling'）。\n"
            "4. environmental_anchors: 环境音锚点英文列表（如 ['hard_braking', 'continuous_honking']），若无则为空列表 []。\n"
            "5. risk_level: 评估路怒风险等级，只能填 0 到 5 的整数。\n\n"
            "【最高指令】：你只能输出一个纯粹的 JSON 对象，绝对不能包含任何其他文字、Markdown符号或解释。禁止在 JSON 中添加任何注释。\n"
            "严格参考以下 JSON 格式输出：\n"
            "{\n"
            '  "gender": "male",\n'
            '  "emotion_label": "anger",\n'
            '  "tone": "shouting",\n'
            '  "environmental_anchors": [],\n'
            '  "risk_level": 4\n'
            "}"
        )

        conversation = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [
                {"type": "audio", "audio_url": audio_path}, 
                {"type": "text", "text": prompt},
            ]},
        ]
        
        text_input = self.qwen_processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = self.qwen_processor(
            text=text_input, 
            audio=audio_array, 
            sampling_rate=16000,
            return_tensors="pt", 
            padding=True
        ).to(self.device, dtype=self.dtype if 'float' in str(self.dtype) else None)

        with torch.no_grad():
            generated_ids = self.qwen_model.generate(**inputs, max_new_tokens=256, temperature=0.1, do_sample=False)
            
        generated_ids = generated_ids[:, inputs.input_ids.size(1):]
        response = self.qwen_processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

        # 剥离可能存在的 markdown 代码块标记
        clean_response = response.replace("```json", "").replace("```", "").strip()
        
        # 暴力提取最外层的 {}
        start_idx = clean_response.find("{")
        end_idx = clean_response.rfind("}") + 1
        
        if start_idx != -1 and end_idx != 0:
            json_str = clean_response[start_idx:end_idx]
            try:
                # 【终极杀招】：优先使用 ast.literal_eval
                # 它可以完美且安全地将带单引号的 Python 字典字符串转换为真正的字典对象
                try:
                    parsed_data = ast.literal_eval(json_str)
                except (ValueError, SyntaxError):
                    # 如果 ast 失败（比如遇到了纯标准 JSON 的 true/false/null），兜底使用 json.loads
                    parsed_data = json.loads(json_str)
                    
                # 提取数据并补全缺失项
                return {
                    "gender": parsed_data.get("gender", "unknown"),
                    "emotion_label": parsed_data.get("emotion_label", "unknown"),
                    "tone": parsed_data.get("tone", "unknown"),
                    "environmental_anchors": parsed_data.get("environmental_anchors", []),
                    "risk_level": parsed_data.get("risk_level", 0)
                }
            except Exception as e:
                logging.error(f"解析彻底失败！Qwen的原始输出是:\n{response}")
                logging.error(f"报错原因: {e}")
        else:
            logging.error(f"未找到括号！Qwen的原始输出是:\n{response}")

    def analyze_clip(self, audio_path: str, transcript: str) -> Dict[str, Any]:
        """统筹调度三大专家，返回结构化字典组"""
        try:
            # 统一加载一次音频数据供所有专家使用
            y, sr = librosa.load(audio_path, sr=16000)
            
            # 1. 物理专家提取
            dsp_feats = self._extract_dsp_features(y, sr)
            # 2. VAD 专家提取
            vad_feats = self._extract_vad(y, sr)
            # 3. LLM 专家提取
            qwen_feats = self._run_qwen(y, audio_path, transcript)
            
            # 返回按域划分的字典
            return {
                "metadata": dsp_feats,
                "vad_features": vad_feats,
                "qwen_features": qwen_feats
            }
        except Exception as e:
            logging.error(f"处理片段 {audio_path} 失败: {e}")
            return None

# ==========================================
# 3. 链路核心组件
# ==========================================
class BiliDataCollector:
    def __init__(self, workspace_dir: str, labeler: BaseAudioLabeler):
        self.workspace = Path(workspace_dir)
        self.raw_audio_dir = self.workspace / "raw_audios"
        self.clips_dir = self.workspace / "clips"
        self.output_dir = self.workspace / "labeled_results"
        
        for d in [self.raw_audio_dir, self.clips_dir, self.output_dir]:
            d.mkdir(parents=True, exist_ok=True)
            
        self.labeler = labeler
        
        logging.info("加载 FSMN-VAD 与 SenseVoiceSmall 模型...")
        # 自动判断设备，优先使用 GPU 以加速推理
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        
        # 加载 VAD 模型（用于提供精准的毫秒级时间戳）
        self.vad_model = AutoModel(model="fsmn-vad", model_revision="v2.0.4", device=device, disable_update=True)
        # 加载 SenseVoice 模型（提取文本和原生声音事件）
        self.asr_model = AutoModel(
            model="FunAudioLLM/SenseVoiceSmall", 
            hub="hf", 
            trust_remote_code=True, 
            device=device,
            disable_update=True
        )

    def download_and_extract_wav(self, url: str) -> Path:
        logging.info(f"开始下载并提取音频: {url}")
        video_id = url.split('/')[-1].split('?')[0] 
        output_template = str(self.raw_audio_dir / f"{video_id}.%(ext)s")
        
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': output_template,
            'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'wav'}],
            'postprocessor_args': ['-ar', '16000', '-ac', '1'],
            'quiet': True,
            'no_warnings': True
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
            
        wav_path = self.raw_audio_dir / f"{video_id}.wav"
        if wav_path.exists():
            return wav_path
        raise FileNotFoundError(f"提取音频失败: {wav_path}")

    def split_into_clips(self, wav_path: Path) -> List[Dict]:
        logging.info(f"正在对 {wav_path.name} 进行 VAD 切分与 SenseVoice 特征提取...")
        
        # 1. 使用 VAD 获取语音段落的时间戳
        # max_end_silence_time: 把句尾静音判定从默认的 800ms 缩短到 400ms，只要稍微停顿喘口气就切断
        # max_single_segment_time: 强制最大切片不超过 10000ms (10秒)，哪怕一直不停地骂也会被强行劈开
        vad_res = self.vad_model.generate(
            input=str(wav_path),
            max_end_silence_time=200,
            max_single_segment_time=6000 
        )
        segments = vad_res[0]['value'] if len(vad_res) > 0 and 'value' in vad_res[0] else []
        
        full_audio = AudioSegment.from_wav(str(wav_path))
        clip_metadata = []
        
        for i, segment in enumerate(segments):
            start_ms, end_ms = segment[0], segment[1]
            
            # 过滤掉小于 1 秒的切片
            if end_ms - start_ms < 1000:
                continue
                
            clip_filename = f"{wav_path.stem}_clip_{i:04d}.wav"
            clip_path = self.clips_dir / clip_filename
            
            # 物理截取并保存
            audio_clip = full_audio[start_ms:end_ms]
            audio_clip.export(str(clip_path), format="wav")
            
            # 2. 调用 SenseVoice 进行高精度 ASR
            asr_res = self.asr_model.generate(input=str(clip_path))
            raw_text = asr_res[0]['text'] if len(asr_res) > 0 else ""
            
            # 3. 解析 SenseVoice 的富文本标签 (格式如: <|zh|><|NEUTRAL|><|Speech|>你喊啥呀<|Laughter|>)
            # 提取语种
            lang_match = re.search(r'<\|(zh|en|yue|ja|ko|nospeech)\|>', raw_text)
            language = lang_match.group(1) if lang_match else "unknown"
            
            # 提取声音事件标签 (过滤掉语种和情绪，保留类似 Speech, Laughter, BGM, Cough 等原生标签)
            all_tags = re.findall(r'<\|.*?\|>', raw_text)
            ignore_tags = {'<|zh|>', '<|en|>', '<|yue|>', '<|ja|>', '<|ko|>', '<|nospeech|>', 
                           '<|HAPPY|>', '<|SAD|>', '<|ANGRY|>', '<|NEUTRAL|>','<|EMO_UNKNOWN|>','<|woitn|>', '<|withitn|>'}
            sensevoice_events = [tag.strip("<|>") for tag in all_tags if tag not in ignore_tags]
            
            # 剥离所有尖括号标签，拿到干干净净的纯文本喂给 Qwen2
            clean_text = re.sub(r'<\|.*?\|>', '', raw_text).strip()
            
            clip_metadata.append({
                "clip_id": f"{wav_path.stem}_{i:04d}",
                "audio_file": str(clip_path),
                "transcript": clean_text,
                "language": language,
                "sensevoice_events": sensevoice_events # 记录原生事件
            })
            
        return clip_metadata

    def process_url(self, url: str):
        try:
            wav_path = self.download_and_extract_wav(url)
            clips_info = self.split_into_clips(wav_path)
            
            logging.info(f"开始使用 MoE 矩阵进行多模态深度打标...")
            final_dataset = []
            
            for clip in clips_info:
                labels = self.labeler.analyze_clip(clip["audio_file"], clip["transcript"])
                if not labels:
                    continue
                
                # 【核心修改点】：严格按照你的目标 JSON 结构组装数据
                data_point = {
                    "clip_id": clip["clip_id"],
                    "metadata": labels["metadata"],
                    "demographics": {
                        "language": clip["language"],
                        "gender": labels["qwen_features"].get("gender", "unknown")
                    },
                    "acoustic_features": {
                        "valence": labels["vad_features"]["valence"],
                        "arousal": labels["vad_features"]["arousal"],
                        "dominance": labels["vad_features"]["dominance"],
                        "pitch_variance": labels["metadata"]["pitch_variance"],
                        "energy_rms": labels["metadata"]["energy_rms"]
                    },
                    "semantic_features": {
                        "context": clip["transcript"],
                        "emotion_label": labels["qwen_features"].get("emotion_label", "unknown"),
                        "tone": labels["qwen_features"].get("tone", "unknown"),
                        "environmental_anchors": labels["qwen_features"].get("environmental_anchors", []),
                        "sensevoice_events": clip["sensevoice_events"], 
                        "risk_level": labels["qwen_features"].get("risk_level", 0)
                    }
                }
                final_dataset.append(data_point)
                
            video_id = wav_path.stem
            json_path = self.output_dir / f"{video_id}_dataset.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(final_dataset, f, ensure_ascii=False, indent=2)
                
            logging.info(f"处理完成！JSON 保存至: {json_path}")
            
        except Exception as e:
            logging.error(f"处理 URL {url} 时出错: {e}")

# ==========================================
# 4. 执行入口
# ==========================================
if __name__ == "__main__":
    # 实例化最新的专家混合打标器
    my_labeler = MoEAudioLabeler(qwen_model_id="Qwen/Qwen2-Audio-7B-Instruct")
    
    pipeline = BiliDataCollector(workspace_dir="./dataset", labeler=my_labeler)
    
    test_urls = [
        "https://www.bilibili.com/video/BV15mrgBxEPa" 
    ]
    
    for url in test_urls:
        pipeline.process_url(url)