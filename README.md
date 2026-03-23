# Intelligent Cockpit Audio-Semantic Alignment Dataset Pipeline

## Overview
本项目是一个全自动音频数据采集与多模态深度打标流水线。采用了专家混合（Mixture of Experts, MoE）架构。系统深度融合了底层物理声学、连续情感坐标（V-A-D）、原生声音事件驱动与大语言模型（LLM）的高阶语义推理，为后续的对比学习（Contrastive Learning）和多模态对齐网络提供高质量数据支撑。

## 核心处理流程 (Pipeline Workflow)

本项目的自动化管线分为四个主要阶段：

1. **媒体下载与音频预处理 (Media Ingestion & Preprocessing)**
   * 接收目标视频的 URL 输入。
   * 调用底层的 `yt-dlp` 与 `ffmpeg`，自动解析视频流，提取纯音频，并统一重采样为符合后续模型输入标准的 16kHz 单声道 `.wav` 格式。
2. **高鲁棒性语音活动检测与硬切分 (VAD & Hard-Cut Segmentation)**
   * 将长音频输入阿里 `FSMN-VAD` 模型，进行毫秒级语音活动检测。
   * 针对连续争吵等极端场景，应用预设的 10 秒物理强切兜底算法（Hard-Cut Fallback），确保输出的切片长度适中，避免连续情感特征在时间轴上被过度平滑。
3. **专家混合特征并行提取 (MoE Feature Extraction)**
   * **客观物理特征**：调用 `librosa` 提取 `energy_rms` 与 `pitch_variance`。
   * **底层声学事件与 ASR**：调用 `SenseVoiceSmall`，在强噪环境下完成高精度中文转录，并独立剥离原生声学事件（如 `Breath`、`Speech` 等）。
   * **连续情感特征**：调用 `Wav2Vec2-VAD` 输出 Valence、Arousal、Dominance 坐标。
   * **高阶语义推理**：将音频波形与 ASR 文本同步送入 `Qwen2-Audio-7B`，推理闭集情绪标签、语气特征与系统级风险评估。
4. **数据清洗与结构化输出 (Data Assembly & Export)**
   * 汇集所有专家模型的输出。
   * 通过内置的抽象语法树（`ast.literal_eval`）安全解析 LLM 结果，过滤无效标记，最终组装并导出标准化的 JSON 结构数据。

## 使用指南

本系统原生支持对 **Bilibili (B站)** 平台公开视频的自动爬取与解析。

### 1. 环境依赖配置
建议在具备至少 24GB VRAM 的 Linux/Ubuntu GPU 环境中执行本管线。
```bash
# 安装基础深度学习与音频处理库
pip install torch torchaudio transformers librosa pydub yt-dlp

# 安装高精度中文语音识别与 VAD 依赖 (需确保为最新版本)
pip install -U funasr modelscope
```

### 2. 配置目标视频 URL
您可以直接在项目主文件 `pipeline.py` 中添加需要采集的 Bilibili 视频链接。

请打开 `pipeline.py`，滚动至文件最底部的 `if __name__ == "__main__":` 执行入口处。找到 `test_urls` 列表变量，将目标视频的完整 URL（例如带有 BV 号的链接）作为字符串添加到列表中即可：

```python
if __name__ == "__main__":
    # 实例化 MoE 打标器
    my_labeler = MoEAudioLabeler(qwen_model_id="Qwen/Qwen2-Audio-7B-Instruct")
    
    # 初始化管线与工作区目录
    pipeline = BiliDataCollector(workspace_dir="./dataset", labeler=my_labeler)
    
    # 【在此处添加 Bilibili 视频 URL】
    # 系统支持批量处理，可在列表中添加多个 URL，使用逗号分隔
    test_urls = [
        "[https://www.bilibili.com/video/BV15mrgBxEPa](https://www.bilibili.com/video/BV15mrgBxEPa)",  
        # "[https://www.bilibili.com/video/BVxxxxxxxxxx](https://www.bilibili.com/video/BVxxxxxxxxxx)" 
    ]
    
    for url in test_urls:
        pipeline.process_url(url)
```

### 3. 执行数据管线
在终端中激活对应的虚拟环境，并运行脚本：
```bash
python pipeline.py
```
首次运行时，系统会自动从 Hugging Face 及远端仓库拉取 SenseVoice 等底层模型权重，请保持网络畅通。

### 4. 查阅输出结果
处理任务完成后，工作区（默认为 `./dataset` 目录）将自动生成三个子文件夹：
* `raw_audios/`：存放从 Bilibili 下载的完整原始音频。
* `clips/`：存放经 VAD 算法精准切割的独立音频段落。
* `labeled_results/`：存放最终的多模态标签文件（`[BV号]_dataset.json`）。

## 数据输出结构示例

输出的 JSON 数据严格对齐多模态联合对齐网络所需的共享语义空间格式：

```json
{
  "clip_id": "BV15mrgBxEPa_0010",
  "metadata": {
    "length_sec": 4.83,
    "sample_rate": 16000,
    "format": "wav",
    "pitch_variance": 25679.2,
    "energy_rms": 0.4818
  },
  "demographics": {
    "language": "zh",
    "gender": "male"
  },
  "acoustic_features": {
    "valence": 0.881,
    "arousal": 0.788,
    "dominance": 0.348
  },
  "semantic_features": {
    "context": "告诉他他说我声大了我他耳朵背我跟他说话声大他说声大了", 
    "emotion_label": "anger",
    "tone": "shouting",
    "environmental_anchors": [], 
    "sensevoice_events": [
      "Speech"
    ],
    "risk_level": 4
  }
}