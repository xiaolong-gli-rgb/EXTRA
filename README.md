## 环境安装

在 `EXTRA` 根目录打开终端，创建训练和测试环境。

```bash
conda create -n extra python=3.11 -y
conda activate extra
python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.24.4 pandas==2.2.3 scikit-learn==1.2.2 einops==0.6.1 tensorboardX==2.6.2.2 tqdm==4.67.1 transformers==4.42.3 huggingface-hub==0.29.3
huggingface-cli download google-bert/bert-base-uncased --include config.json model.safetensors vocab.txt tokenizer.json tokenizer_config.json --local-dir ./pretrained_model
```

仅使用 CPU 时，将安装 PyTorch 命令中的 `cu118` 改为 `cpu`。

仅在需要用 Gemma 生成解释时，另建 GPU 环境。

```bash
conda create -n extra-gemma python=3.10 -y
conda activate extra-gemma
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install transformers==5.9.0 accelerate==1.13.0 pandas==2.3.3 numpy==2.2.6 opencv-python-headless==4.13.0.92 pillow librosa soundfile tqdm
conda activate extra
```

## 运行程序

以下命令均在 `EXTRA` 根目录执行。以 MOSI 为例，已有 `datasets/mosi_unaligned_50_reason.pkl` 时，直接从训练开始。

### 准备特征

将基础特征放在 `datasets/mosi_unaligned_50.pkl`。其 `train`、`valid`、`test` 三个划分均需包含 `id`、`raw_text`、`text_bert`、`audio`、`vision` 和 `regression_labels`。

已有 `audio_exp_gemma.jsonl`、`video_exp_gemma.jsonl` 和 `gemma_text_exp.jsonl` 时，将它们放在 `EXTRA_omni_exp/MOSI/`，跳到合并步骤。

如需生成这三个文件，将 Gemma 权重放在 `models/gemma-4-E4B-it/`，将含 `Id` 和 `Text` 列的样本表放在 `datasets/mosi/all.tsv`。对于编号为 `video1$_$2` 的样本，音频和视频分别放在 `datasets/mosi/raw_audio/video1/2.wav` 和 `datasets/mosi/raw_data/video1/2.mp4`。

```bash
conda activate extra-gemma
python EXTRA_omni_exp/MOSI/gemma_audio_exp.py
python EXTRA_omni_exp/MOSI/gemma_video_exp.py
python EXTRA_omni_exp/MOSI/gemma_text_exp.py
```

合并解释和基础特征，生成 `datasets/mosi_unaligned_50_reason.pkl`。

```bash
conda activate extra
python EXTRA_omni_exp/merge_feature.py --datasetName mosi --variant unaligned
```

### 训练

```bash
conda activate extra
python EXTRA_train.py --datasetName mosi --device 0 --n_epochs 101 --num_workers 0
```

### 测试

加载上述训练保存在 `checkpoint/EXTRA_Demo_seed16/mosi/` 下的权重。

```bash
python EXTRA_test.py --datasetName mosi --device 0
```

使用其他权重时，追加 `--test_checkpoint 路径/文件名.pth`。使用其他特征文件时，在训练和测试命令中都追加 `--dataPath 路径/文件名.pkl`。

运行 MOSEI 时，将上述路径和命令中的 `MOSI`、`mosi` 分别替换为 `MOSEI`、`mosei`。

### 运行 MOSI 补充实验

将命令中的权重路径替换为实际的 MOSI 权重文件。仅使用 CPU 时，将 `cuda:0` 改为 `cpu`。

```bash
python supplementary_experiments/run_checkpoint_experiments.py --checkpoint ./checkpoint/mosi.pth --device cuda:0
```

### 运行单元测试

```bash
python -m unittest discover -s EXTRA_omni_exp/tests
python -m unittest discover -s checkpoint_experiments/tests
```
