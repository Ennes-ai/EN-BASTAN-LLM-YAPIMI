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



def ddf_setup(rank , world_size):
    
    """
    rank (Süreç Kimliği): O an çalışan Python sürecinin benzersiz ID numarasıdır.

    Örneğin 2 adet GPU'n varsa: rank 0 birinci GPU'yu, rank 1 ise ikinci 
    GPU'yu temsil eder.

    rank 0 (Master Process): Genellikle "Ana İşçi" olarak seçilir. 
    Modeli diske kaydetme, ekrana print basma veya log tutma işlerini 
    sadece rank 0 yapar ki aynı loglar ekrana 2 kere basılmasın.

    world_size (Toplam Süreç Sayısı): Eğitime katılan toplam GPU/süreç 
    sayısıdır. (Örn: Tek bilgisayarda 2 ekran kartı kullanıyorsan 
    world_size = 2 olur).
    """
    
    
    
    #! GPU'ları aynı makine üzerine alıyoruz , sürecin nerede çalıştığını anlatmak için
    os.environ["MASTER_ADDR"] = "localhost"
    #! Sürecin haberleşmeyi başşlatacağı herhangi boş bir port
    os.environ["MASTER_PORT"] = "12345"
    
    
    #* sisteme göre haberleşme motoru seçimi
    
    if platform.system() == "Windows":
        os.environ["USE_LIBUV"] = "0"
        init_process_group(backend="gloo" ,rank=rank , world_size= world_size)
    else: 
        init_process_group(backend="nccl" , rank=rank,world_size=world_size)
        
        
    """
    Windows Tarafı:
    USE_LIBUV = "0": PyTorch'un Windows derlemelerinde varsayılan 
    asenkron ağ kütüphanesi olan libuv bazen kilitlenmelere neden olur.
    Bu satır libuv'yi kapatarak Windows'ta DDP'nin çökmesini engeller.

    backend="gloo": Gloo (Meta/Facebook tarafından geliştirilen 
    iletişim kütüphanesi), Windows ortamında ve hem CPU hem GPU 
    süreçleri arasında son derece kararlı çalışır.
    
    
    Linux / macOS Tarafı:
    backend="nccl": NCCL (NVIDIA Collective Communication Library), 
    NVIDIA'nın doğrudan kendi GPU'ları arası yüksek hızlı iletişim 
    (NVLink / PCIe) için geliştirdiği en hızlı backend'dir.
    Linux sistemlerde GPU'lar arası gradyan senkronizasyonu maksimum
    bant genişliğiyle NCCL üzerinden yapılır.
    """
    
    torch.cuda.device(rank) #! Hangi GPU da çalışacağını söyler