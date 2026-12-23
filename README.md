# Retina AI

Diyabetik retinopati araştırması için yerel Türkçe web uygulaması. EfficientNet-B3 ve DenseNet121 tahminlerini karşılaştırır, eşit ağırlıklı ensemble hesaplar, Grad-CAM haritaları ve dört sayfalık PDF üretir. İsteğe bağlı yerel Ollama asistanı analiz verileri üzerinde çalışır.

## Windows kurulumu

Python 3.12 x64, Python 3.14 x64 ve Node.js/npm gerekir. Depoyu klonlayın. [Model dosyaları sürümünden](https://github.com/Sefa-Celenk/RetinaAI/releases/tag/model-assets-v1) iki arşivi indirin ve ZIP olarak `start.cmd` ile aynı klasöre yerleştirin.

- `EfficientNet_B3_Results.zip` (~205 MB)
- `DenseNet121_Results.zip` (~510 MB)

İlk kurulumda paket depolarına erişim gerekir. CMD’de proje klasöründen çalıştırın.

```cmd
py -3.14 -m venv .retina\app-env
py -3.12 -m venv .retina\dense-env
.retina\app-env\Scripts\python.exe -m pip install -r requirements\windows-efficientnet.lock
.retina\dense-env\Scripts\python.exe -m pip install -r requirements\windows-densenet-api.lock
cd frontend
npm ci --ignore-scripts --no-audit --no-fund
npm run build
cd ..
start.cmd
```

Arayüzü [127.0.0.1:8000](http://127.0.0.1:8000) adresinden açın. İlk açılışta arşivler doğrulanır ve ağırlıklar hazırlanır. Durdurmak için CMD’de `Ctrl+C` kullanın.

Yerel asistanın dil modeli modu için Ollama ve kurulu `qwen2.5:1.5b` gerekir. Ollama erişilemezse kural tabanlı yanıt kullanılır. Demo Merkezi, mevcutsa yerel `Retina_Test_Images.zip` arşivini gösterir.

Çevrimdışı kurulumda wheel dosyalarını `.retina/wheels` altına koyun. Her iki pip komutuna `--no-index --find-links .retina\wheels`, npm komutuna `--offline` ekleyin. npm önbelleğinde kilitli paketler bulunmalıdır.

## Kullanım kapsamı

Akademik araştırma prototipidir. Çıktılar klinik tanı veya tedavi kararlarında kullanılmaz. Arşiv OOF metrikleri kayıtlı dış test tahminlerine aittir. Analizler cihazda işlenir.
