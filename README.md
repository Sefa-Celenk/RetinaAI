# Retina AI

Diyabetik retinopati araştırması için yerel Türkçe web uygulaması. EfficientNet-B3 ve DenseNet121 tahminlerini karşılaştırır, eşit ağırlıklı ensemble hesaplar, Grad-CAM haritaları ve dört sayfalık PDF üretir. İsteğe bağlı yerel Ollama asistanı analiz verileri üzerinde çalışır.

## Windows kurulumu

Python 3.12 x64, Python 3.14 x64 ve Node.js/npm gerekir. Eğitimden alınan iki sonuç arşivini proje köküne yerleştirin.

- EfficientNet_B3_Results.zip
- DenseNet121_Results.zip

Çevrimdışı kurulum için uyumlu Python wheel dosyalarını .retina/wheels dizinine koyun ve npm önbelleğinin hazır olduğunu doğrulayın. CMD üzerinde çalıştırın.

```cmd
py -3.14 -m venv .retina\app-env
py -3.12 -m venv .retina\dense-env
.retina\app-env\Scripts\python.exe -m pip install --no-index --find-links .retina\wheels -r requirements\windows-efficientnet.lock
.retina\dense-env\Scripts\python.exe -m pip install --no-index --find-links .retina\wheels -r requirements\windows-densenet-api.lock
cd frontend
npm ci --offline --ignore-scripts --no-audit --no-fund
npm run build
cd ..
start.cmd
```

Arayüzü http://127.0.0.1:8000 adresinden açın. Yerel asistan için Ollama ve qwen2.5:1.5b gerekir. Demo Merkezi, varsa yerel Retina_Test_Images.zip arşivini kullanır.

## Kullanım kapsamı

Akademik araştırma prototipidir. Çıktılar klinik tanı veya tedavi kararlarında kullanılmaz. Arşiv OOF metrikleri kayıtlı dış test tahminlerine aittir. Analizler cihazda işlenir.
