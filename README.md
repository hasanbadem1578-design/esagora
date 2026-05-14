# 🎪 ESAGORA — Eskişehir Etkinlik Öneri Sistemi

Eskişehir'deki etkinlikler için makine öğrenmesi tabanlı hibrit öneri sistemi.

## Özellikler

- **Hibrit Öneri Motoru**: İçerik tabanlı (TF-IDF) + İşbirlikçi filtreleme (cosine similarity)
- **Kişiselleştirilmiş Öneriler**: Kullanıcının beğendiği/beğenmediği etkinliklere göre sıralama
- **Soğuk Başlatma**: Yeni kullanıcılar için beğeni listesi ile anlık öneri
- **Benzer Etkinlikler**: Her etkinlik için içerik benzerliğine dayalı öneri
- **Arama & Filtreleme**: Etkinlik adı ve açıklamasında tam metin arama
- **REST API**: Flask tabanlı JSON API
- **Web Arayüzü**: Tek sayfa uygulama (vanilla JS)

## Teknik Mimari

```
┌─────────────────────────────────────────────────────┐
│                    Flask API (port 5050)             │
├─────────────────────────────────────────────────────┤
│              EsagoraRecommender                      │
│  ┌──────────────────┐  ┌─────────────────────────┐  │
│  │  Content-Based   │  │  Collaborative Filter   │  │
│  │  TF-IDF + Cosine │  │  User-Item Matrix       │  │
│  │  weight: 0.4     │  │  weight: 0.6            │  │
│  └──────────────────┘  └─────────────────────────┘  │
│              Hibrit Skor = CB×0.4 + CF×0.6          │
├─────────────────────────────────────────────────────┤
│  events.xlsx (306 etkinlik)  users.csv (507 kullanıcı) │
└─────────────────────────────────────────────────────┘
```

### Algoritma Detayları

**İçerik Tabanlı (Content-Based)**
- Etkinlik etiketleri + adı + açıklaması TF-IDF vektörüne dönüştürülür
- `max_features=500`, `ngram_range=(1,2)`
- Etkinlikler arası cosine benzerlik matrisi (N×N)

**İşbirlikçi Filtreleme (Collaborative)**
- Kullanıcı-etkinlik matrisi: beğendi=+1, beğenmedi=-1, bilinmiyor=0
- Transpose matris üzerinden etkinlik-etkinlik cosine benzerliği
- Beğenilen etkinliklere yakın, beğenilmeyenlerden uzak önerir

**Hibrit Skor**
```python
hybrid = 0.4 × normalize(cb_scores) + 0.6 × normalize(cf_scores)
```

## Kurulum

```bash
# Bağımlılıkları yükle
pip install -r requirements.txt

# Uygulamayı başlat
python app.py
```

Tarayıcıda aç: http://localhost:5050

## API Endpoints

| Method | Endpoint | Açıklama |
|--------|----------|----------|
| GET | `/api/stats` | Toplam etkinlik, kullanıcı, etiket sayısı |
| GET | `/api/events` | Etkinlik listesi (sayfalama, arama, etiket filtresi) |
| GET | `/api/events/<id>` | Etkinlik detayı |
| GET | `/api/events/<id>/similar` | Benzer etkinlikler |
| GET | `/api/recommend/<user_id>` | Kullanıcıya özel öneriler |
| POST | `/api/recommend/cold` | Soğuk başlatma önerisi |
| GET | `/api/popular` | Katılımcı sayısına göre popüler etkinlikler |
| GET | `/api/users` | Kullanıcı listesi |

### Sorgu Parametreleri

`GET /api/events?page=1&per_page=20&q=konser&tag=müzik`

`GET /api/recommend/<user_id>?n=10`

`POST /api/recommend/cold`
```json
{
  "liked": ["evt_001", "evt_002"],
  "disliked": ["evt_003"],
  "n": 10
}
```

## Veri Seti

- **306 etkinlik**: Eskişehir'deki gerçek etkinlik verileri (konser, festival, tiyatro, spor, workshop vb.)
- **507 kullanıcı**: Her biri beğendiği ve beğenmediği etkinlik listeleriyle

## Teknolojiler

- Python 3.10+
- Flask 3.1
- pandas, NumPy
- scikit-learn (TF-IDF, cosine_similarity)
- openpyxl (Excel okuma)
- Vanilla JS (frontend)

## Proje Yapısı

```
esagora/
├── app.py              # Flask uygulaması ve API endpoints
├── requirements.txt
├── data/
│   ├── events.xlsx     # Etkinlik veri seti
│   └── users.csv       # Kullanıcı tercih verileri
├── src/
│   ├── __init__.py
│   ├── data_loader.py  # Veri yükleme ve ön işleme
│   └── recommender.py  # Hibrit öneri motoru
└── templates/
    └── index.html      # Web arayüzü (SPA)
```

## Geliştirici

**Hasan Badem** — Eskişehir Teknik Üniversitesi, Bilgisayar Mühendisliği
