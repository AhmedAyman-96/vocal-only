# صوت من غير موسيقى

ويب اب بيشيل الموسيقى من الأغاني ويسيب صوت المغني بس. كله بيشتغل جوه المتصفح: مفيش سيرفر، والأغنية مبتترفعش في أي مكان.

## التشغيل على جهازك

لازم سيرفر محلي (فتح `index.html` بدبل كليك مش هيشتغل):

```bash
python3 -m http.server 8000
```

وبعدين افتح http://localhost:8000

## النشر على GitHub Pages

Settings ← Pages ← Source: **Deploy from a branch** ← Branch: **main** و **/(root)** ← Save.
بعد دقيقة أو اتنين الموقع هيبقى على `https://ahmedayman-96.github.io/vocal-only/`.

## الملفات

| الملف | وظيفته |
|---|---|
| `index.html` | الواجهة، تقسيم الأغنية وتجميعها، التشغيل والحفظ |
| `engine.js` | تحويل الصوت لطيف ترددي والعكس، وتشغيل الموديل |
| `worker.js` | تشغيل المحرك في الخلفية |
| `model.onnx` | موديل SCNet (مخرج الصوت البشري بس) |
| `ort.js`, `ort.wasm` | ONNX Runtime Web |
| `lame.js` | تحويل MP3 |

مفيش build ولا npm. الحد الأقصى للأغنية 10 دقايق (`MAX` في `index.html`).

رخص المكونات في `THIRD_PARTY_LICENSES.txt`.
