import sys
import torch
print('Python 环境路径:', sys.executable)
print('PyTorch 版本:', torch.__version__)
print('CUDA 是否可用:', torch.cuda.is_available())