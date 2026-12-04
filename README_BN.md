# Brain MRI Tumor Detection, Segmentation & Analysis System

## ফাইল পরিচিতি
| ফাইল | কাজ |
|---|---|
| data_utils.py | NIfTI/PNG লোড, নরমালাইজ, 3D থেকে 2D স্লাইস বের করা |
| dip_preprocessing.py | Module 1: Gamma/Log/Bit-plane, Histogram, CLAHE, Noise+Filters (PSNR/SSIM), Sharpening, FFT |
| dip_segmentation.py | Module 2: Sobel/Prewitt/Roberts/Canny, Thresholding, Morphology, Watershed, Region growing, regionprops |
| train_models.py | Module 3: CNN + U-Net ট্রেনিং |
| evaluate.py | Module 4: Classical vs U-Net (Dice, IoU, Precision, Recall, F1) + 3D ভলিউম |
| app.py | Module 5: Streamlit ড্যাশবোর্ড |

## Google Colab-এ চালানোর ধাপ (প্রতিটা আলাদা cell)

**Cell 1: Drive মাউন্ট ও প্রজেক্ট ফোল্ডার**
```python
from google.colab import drive
drive.mount('/content/drive')
```
প্রজেক্ট ফোল্ডারটা Drive-এ আপলোড করো (ZIP আনজিপ করে), তারপর:
```python
%cd /content/drive/MyDrive/brain_mri_project
!pip install -q nibabel pyngrok streamlit scikit-image opencv-python-headless
```

**Cell 2: ডেটাসেট (Decathlon Task01_BrainTumour, NIfTI)**
```python
!pip install -q gdown
!gdown 1A2IU8Sgea1h3fYLpYtFb2v7NYdMjvEhU -O /content/Task01.tar
!mkdir -p /content/data_raw && tar -xf /content/Task01.tar -C /content/data_raw
```
গুগল ড্রাইভ লিংক কাজ না করলে medicaldecathlon.com থেকে Task01_BrainTumour.tar ডাউনলোড করে Drive-এ রেখে সেখান থেকে tar -xf করো।
এরপর ফোল্ডারের ভেতরে imagesTr ও labelsTr আছে কিনা দেখো: `!ls /content/data_raw/Task01_BrainTumour`

**Cell 3: 3D ভলিউম থেকে স্লাইস বানানো (৪০ জন রোগী)**
```python
!python data_utils.py /content/data_raw/Task01_BrainTumour 40
```

**Cell 4: DIP ডেমো (Module 1 ও 2) — ডেটা ছাড়াও চলে**
```python
!python dip_preprocessing.py
!python dip_segmentation.py
```
ছবিগুলো outputs/ ফোল্ডারে সেভ হবে। Colab-এ দেখতে:
```python
from IPython.display import Image, display
import glob
for f in sorted(glob.glob('outputs/dip_demo/*.png')+glob.glob('outputs/seg_demo/*.png')): display(Image(f))
```

**Cell 5: ট্রেনিং (Runtime → GPU T4 অন করে)**
```python
!python train_models.py
```

**Cell 6: তুলনা (Classical vs U-Net)**
```python
!python evaluate.py
```

**Cell 7: Streamlit চালানো (pyngrok)**
ngrok.com-এ ফ্রি অ্যাকাউন্ট খুলে Authtoken নাও।
```python
from pyngrok import ngrok
import subprocess, time
ngrok.set_auth_token("YOUR_NGROK_TOKEN")
subprocess.Popen(["streamlit","run","app.py","--server.port","8501","--server.headless","true"])
time.sleep(5)
print(ngrok.connect(8501))
```
যে লিংক আসবে সেটা ব্রাউজারে খোলো।

**বিকল্প (localtunnel):**
```python
!npm install -g localtunnel
!streamlit run app.py --server.port 8501 &>/content/log.txt &
!curl ipv4.icanhazip.com   # এটা পাসওয়ার্ড হিসেবে লাগবে
!npx localtunnel --port 8501
```

## সম্ভাব্য সমস্যা
- ট্রেনিং খুব ধীর: Runtime → GPU চালু আছে কিনা দেখো।
- Dice কম: epochs বাড়াও (train_models.py এর main(unet_epochs=30)), রোগী বাড়াও (৬০)।
- Classical সেগমেন্টেশন খারাপ: dip_segmentation.py তে `classical_tumor_segmentation` এর threshold/morphology size পাল্টাও।
