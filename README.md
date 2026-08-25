# ស្តាប់ខ្មែរ — Khmer Speech-to-Text

Website បម្លែងសំឡេងភាសាខ្មែរទៅជាអក្សរ — ផ្ដោតលើសំឡេងមិនច្បាស់ (ទូរស័ព្ទ, សំឡេងរំខាន, សូរតំបន់)។

```
khmer-stt/
├── index.html          # Frontend ពេញលេញ (មិនត្រូវការ build — បើកក្នុង browser បានទែ)
└── backend/
    ├── main.py         # FastAPI: /api/transcribe
    ├── requirements.txt
    └── .env.example
```

## ១. សាកល្បង Frontend (ឥឡូវនេះផ្ទាល់)

ចុចមើល `index.html` ក្នុង browser។ មុខងារដែលដំណើរការពិត៖

- Upload ដោយ drag & drop ឬជ្រើសឯកសារ
- ថតសំឡេងផ្ទាល់ពីមីក្រូហ្វូន (MediaRecorder)
- មើលឧទាហរណ៍ transcript ជាមួយ timestamp
- កែអក្សរផ្ទាល់ (contenteditable) + ចុច timestamp ដើម្បីស្តាប់
- ស្វែងរកក្នុង transcript
- Export TXT / SRT / VTT និងចម្លងទាំងអស់

ការបម្លែងបច្ចុប្បន្នជាឧទាហរណ៍ — ត្រូវភ្ជាប់ backend ដើម្បីប្រើគេពិតប្រាកដ។

## ២. ដំណើរការ Backend

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # ដាក់ API key
export $(grep -v '^#' .env | xargs)
uvicorn main:app --reload --port 8000
```

ត្រូវមាន `ffmpeg` និង `ffprobe` នៅលើម៉ាសឺន។

## ៣. ភ្ជាប់ Frontend ទៅ Backend

ក្នុង `index.html` បន្ថែម function នេះ និងហៅវាពីក្នុង `run()` ជំនួសឱ្យឧទាហរណ៍៖

```js
async function transcribeReal(file){
  const fd = new FormData();
  fd.append("file", file);
  const r = await fetch("http://localhost:8000/api/transcribe", {
    method: "POST", body: fd
  });
  if(!r.ok) throw new Error(await r.text());
  const data = await r.json();
  return data.segments.map(s => ({
    s: s.start, e: s.end, spk: s.speaker, t: s.text
  }));
}
```

## ៤. ជម្រើស ASR

| Provider | គាំទ្រខ្មែរ | ចំណាំ |
| --- | --- | --- |
| ElevenLabs Scribe | ✅ `khm` | គុណភាពល្អបំផុតក្នុងការសាកល្បង មាន word timestamp |
| AssemblyAI | ✅ `km` | API ងាយស្រួល មាន speaker labels |
| Gladia | ✅ | មាន real-time |
| Google STT | ✅ `km-KH` | ចាស់ជាង តែមានស្ថេរភាព |
| Whisper ដើម | ❌ | WER ជិត 100% — **មិនគួរប្រើទេ** |

## ៥. ដំណាក់កាលបន្ទាប់ — Fine-tune ម៉ូដែលខ្លួនឯង

ដើម្បីធន់នឹងសំឡេងមិនច្បាស់បានពិតប្រាកដ៖

1. **Dataset ចំណាយ០**៖ `google/fleurs` (km_kh), OpenSLR SLR42, `seanghay/km-speech-corpus`, `rinabuoy/khm-asr-open`
2. **Dataset ខ្លួនឯង**៖ ៥០–៣០០ ម៉ោង សំឡេងពិត (ការប្រជុំ, ព័ត៌មាន, ទូរស័ព្ទ, សូរតំបន់)
3. **Augmentation**៖ noise SNR ១០–៣០dB, reverb, speed 0.9–1.1x, codec 8kHz, SpecAugment
4. **Train**៖ `whisper-large-v3` + LoRA
5. **វាស់**៖ CER (មិនមែន WER) — គោលដៅ CER < ១០% សំឡេងច្បាស់, < ២៥% សំឡេងមិនច្បាស់
6. **Deploy**៖ `faster-whisper` (CTranslate2) លើ GPU L4/A10

## ៦. ការដោះស្រាយភាសាខ្មែរក្នុង code

- `normalize_khmer()` ក្នុង `main.py` ធ្វើ NFC, ដក ZWSP លើស, ចំនុចចន្លោះ
- ការចែកប្រយោគមិនអាចពឹងលើ space បានទេ — `group_words()` ចែកតាមចន្លោះស្ងាត់ (VAD gap)
- សម្រាប់ search/រាប់ពាក្យ បន្ថែម `khmer-nltk` ឬ `khmercut`
- Font លើ web៖ Kantumruy Pro ឬ Noto Sans Khmer (មានរួចហើយក្នុង `index.html`)
