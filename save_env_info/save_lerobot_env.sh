#!/bin/bash
# ============================================================
#  save_lerobot_env.sh
#  保存当前 lerobot 环境的完整配置、版本与硬件信息
#  作者: Ruan minchi & ChatGPT助手
#  日期: $(date)
# ============================================================

# 获取当前时间戳
timestamp=$(date +"%Y-%m-%d_%H-%M")
txtfile="lerobot_env_report_${timestamp}.txt"
ymlfile="lerobot_env_${timestamp}.yml"

echo "🔍 正在收集环境信息..."
echo "TXT 报告将保存到: ${txtfile}"
echo "YML 环境文件将保存到: ${ymlfile}"

# 写入基础信息
echo "==========================================" > $txtfile
echo "📅 生成时间: $(date)" >> $txtfile
echo "👤 用户: $(whoami)" >> $txtfile
echo "💻 主机名: $(hostname)" >> $txtfile
echo "📂 当前目录: $(pwd)" >> $txtfile
echo "==========================================" >> $txtfile

# Python 版本
echo -e "\n🐍 Python 版本:" >> $txtfile
python --version >> $txtfile 2>&1

# Conda 环境名
echo -e "\n📦 当前 Conda 环境:" >> $txtfile
conda info --envs | grep "*" >> $txtfile 2>&1

# CUDA 工具链版本
echo -e "\n⚙️ CUDA (nvcc) 版本:" >> $txtfile
if command -v nvcc &> /dev/null
then
    nvcc --version >> $txtfile 2>&1
else
    echo "nvcc 未找到 (可能未加入 PATH)" >> $txtfile
fi

# NVIDIA 驱动信息
echo -e "\n🖥️ NVIDIA 驱动与 GPU 信息:" >> $txtfile
if command -v nvidia-smi &> /dev/null
then
    nvidia-smi >> $txtfile 2>&1
else
    echo "nvidia-smi 未找到" >> $txtfile
fi

# PyTorch 信息
echo -e "\n🔥 PyTorch 相关信息:" >> $txtfile
python -c "import torch; 
print(f'Torch version: {torch.__version__}');
print(f'CUDA version: {torch.version.cuda}');
print(f'cuDNN version: {torch.backends.cudnn.version()}');
print(f'CUDA available: {torch.cuda.is_available()}');
print(f'GPU device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}');
" >> $txtfile 2>&1

# torchvision / torchaudio
echo -e "\n🎞️ Torchvision / Torchaudio 版本:" >> $txtfile
python -c "import torchvision, torchaudio;
print(f'Torchvision: {torchvision.__version__}');
print(f'Torchaudio: {torchaudio.__version__}');
" >> $txtfile 2>&1

# LeRobot / Transformers
echo -e "\n🤖 LeRobot / Transformers 版本:" >> $txtfile
python -c "import importlib; 
for lib in ['lerobot','transformers']:
    try:
        m = importlib.import_module(lib)
        print(f'{lib}: {m.__version__}')
    except Exception as e:
        print(f'{lib}: 未安装 ({e})')
" >> $txtfile 2>&1

# 导出 Conda 环境为 YML
echo -e "\n📦 导出 Conda 环境文件:" >> $txtfile
conda env export > $ymlfile
echo "已保存 Conda 环境至 $ymlfile" >> $txtfile

# Conda 包列表
echo -e "\n📋 Conda 包列表:" >> $txtfile
conda list >> $txtfile 2>&1

# Pip 包列表
echo -e "\n📦 Pip 包列表:" >> $txtfile
pip list >> $txtfile 2>&1

echo -e "\n✅ 环境信息已保存！" | tee -a $txtfile
echo -e "📄 TXT 报告: ${txtfile}"
echo -e "🧬 YML 文件: ${ymlfile}"
