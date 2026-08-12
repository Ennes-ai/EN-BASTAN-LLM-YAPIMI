# ==============================================================================
#* Orijinal Kaynak: Sebastian Raschka - "Build a Large Language Model From Scratch"
#* Lisans: Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
#* Orijinal Repo: https://github.com/rasbt/LLMs-from-scratch
#*
#* Hazırlayan / Türkçe Çalışma: Enes Dursun
#* Not: EK A - PyTorch'a Başlangıç (Bölüm 3)
# ==============================================================================

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader , Dataset


#* Yeni importlar
import os
import platform
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

