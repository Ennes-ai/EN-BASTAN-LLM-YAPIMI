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
    os.environ["MASTER_PORT"] = "29500"
    
    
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
    
    torch.cuda.set_device(rank) #! Hangi GPU da çalışacağını söyler
    
class ToyDataset(Dataset):
    def __init__(self,X,y):
        self.features = X
        self.labels = y
        
        
    def __getitem__(self, index):
        one_x = self.features[index]
        one_y = self.labels[index]
        return one_x,one_y
    
    
    def __len__(self):
        return self.labels.shape[0]
    
    #!model sınıfımız
class NeuralNetwork(torch.nn.Module):
    def __init__(self, input_num , out_num):
        super().__init__()
        
        
        self.layers = torch.nn.Sequential(
            
            torch.nn.Linear(in_features= input_num , out_features= 30),
            torch.nn.ReLU(),
            
            torch.nn.Linear(in_features= 30 ,out_features= 20),
            torch.nn.ReLU(),
            
            torch.nn.Linear(in_features=20 , out_features= out_num)
            
        )
        
        
    def forward(self,x):
        logits = self.layers(x)
        return logits

#! data set hazırlamak için kullandığımız fonksiyon
def prepare_dataset():
    X_train = torch.tensor([
        [-1.2, 3.1],
        [-0.9, 2.9],
        [-0.5, 2.6],
        [2.3, -1.1],
        [2.7, -1.5]
    ])
    y_train = torch.tensor([0, 0, 0, 1, 1])

    X_test = torch.tensor([
        [-0.8, 2.8],
        [2.6, -1.6],
    ])
    y_test = torch.tensor([0, 1])
    
    
    train_ds = ToyDataset(X= X_train ,y = y_train)
    test_ds = ToyDataset(X= X_test , y = y_test)
    
    train_loader = DataLoader(
        dataset= train_ds,
        batch_size= 2,
        shuffle= False, #* false yapıyoruz çünkü DistributedSampler var
        pin_memory= True, #* İşlemci (CPU) belleği ile Ekran Kartı (GPU) belleği arasındaki veri aktarımını donanımsal olarak optimize eder.
        drop_last= True,
        sampler=DistributedSampler(train_ds) #! eğer cok GPU var ise veriyi bu GPUlar üzerinde paylaştırır
    )
    
    test_loader = DataLoader(
        dataset=test_ds,
        batch_size=2,
        shuffle=False,
    )
    
    return train_loader , test_loader



def main(rank, world_size, num_epochs):
    
    ddf_setup(rank= rank,
              world_size= world_size
              )
    
    train_loader , test_loader = prepare_dataset()
    
    model = NeuralNetwork(input_num= 2 , out_num= 2)
    model.to(rank)
    optimizer = torch.optim.SGD(params= model.parameters() , lr=0.5)
    
    model = DDP(model, device_ids=[rank])    
    #! modelimiz artık DDP kutusunun içine girer DDP ise bizim modelimizi .module isimli bir değişkene saklar
    """
    1. DDP(model, ...) Ne Yapar? (Sarmalama / Wrapper)
    Oluşturduğun ham modeli DDP() fonksiyonunun içine koyduğunda 
    PyTorch şu iki kritik görevi üstlenir:

    İlk Ağırlıkları Eşitleme (Broadcast): Eğitim başlamadan hemen önce 
    rank 0 (ana GPU) üzerindeki ağırlıkları alır ve diğer tüm GPU'lara 
    kopyalar. Böylece tüm GPU'lar eğitime birebir aynı ağırlıklarla başlar.

    Otomatik Gradyan Senkronizasyonu (All-Reduce): Eğitim sırasında 
    loss.backward() çağrıldığında, DDP arka planda otomatik kancalar (hooks) 
    tetikler. Her GPU'nun hesapladığı gradyanları birbiriyle paylaşmasını ve 
    ortalamasını almasını sağlar.
    """
    
    
    for epoch in range(num_epochs):
        
        train_loader.sampler.set_epoch(epoch) #* modelin her epoch'da karıştırılmasını sağlar, eğer yapılmazsa tüm epochlarda birebir aynı
        #* aynı sıra ile işlendiği için model overfittiing yapmaya başlar
        
        model.train()

        for features,labels in train_loader:
            
            features, labels = features.to(rank), labels.to(rank)
            
            logits = model(features)
            loss = F.cross_entropy(input= logits , target= labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            print(f"[GPU{rank}] Epoch: {epoch+1:03d}/{num_epochs:03d}"
                  f" | Batchsize {labels.shape[0]:03d}"
                  f" | Train/Val Loss: {loss:.2f}")
        
        model.eval()

    try:
        train_acc = compute_accuracy(model= model,
                                     dataloader= train_loader,
                                     device= rank)
        print(f"[GPU{rank}] Eğitim doğruluğu {train_acc}")
        test_acc = compute_accuracy(model= model,
                                    dataloader=test_loader,
                                    device= rank)
        print(f"[GPU{rank}] Test doğruluğu {test_acc}")

    except ZeroDivisionError as e:
        raise ZeroDivisionError(
        f"{e}\n\nBu betik 2 GPU için tasarlanmıştır. Şu şekilde çalıştırabilirsiniz:\n"
        "CUDA_VISIBLE_DEVICES=0,1 python DDP-script.py\n"
        f"Veya {torch.cuda.device_count()} GPU üzerinde çalıştırmak için 103 ile 107. satırlar arasındaki kodun yorum işaretlerini kaldırabilirsiniz."
        )
    destroy_process_group() #! temiz bir şekilde distributed moddan çıkmak için

def compute_accuracy(model , dataloader, device):
    model = model.eval()
    correct = 0.0
    total_examples = 0
    
    for index,(features , labels) in enumerate(dataloader):
        
        features, labels = features.to(device), labels.to(device)
        
        with torch.no_grad():
            logits = model(features)
            
        predictions = torch.argmax(logits ,dim =1)
        compare = labels == predictions
        correct += torch.sum(compare)
        total_examples += len(compare)
    
    return (correct / total_examples).item()



if __name__ == "__main__":
    #print("PyTorch versiyon:", torch.__version__)
    #print("CUDA kullanabilirmi:", torch.cuda.is_available())
    #print("kullanılabilir gpu sayısı:", torch.cuda.device_count())
 
    # NOT: mp.spawn öncesinde sakın torch.cuda.is_available() 
    # veya torch.cuda.device_count() ÇAĞIRMA! 
    # Windows'ta CUDA context çakışmasına (exit code 3221225477) neden olur
    
    
    torch.manual_seed(123)
    
    
    
    num_epochs = 3
    world_size = 1
    print("DDP epitimi başlıyorrr")
    mp.spawn(main, args=(world_size, num_epochs), nprocs=world_size)
    """
    Bu tek satır, torch.multiprocessing modülünü kullanarak birden fazla GPU üzerinde çalışacak Python süreçlerini aynı anda başlatır.
    """
    