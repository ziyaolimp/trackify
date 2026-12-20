# Trackify

Mikro sahibkar üçün səsli uçot köməkçisi. Satışı, xərci və hazırlanan malı **səslə, yazı ilə və ya çek şəkli ilə** deyirsiniz, Trackify gəlir-xərci və maya dəyərini hesablayır.
Rəqəmləri süni intellekt yox, **sabit düsturlar** hesablayır. Tətbiq həm də **növbəti 30 gündə nə qədər pul çıxacağını** proqnozlaşdırır. Süni intellekt yalnız mətni və çeki oxuyur və hər qeyd sizin təsdiqinizdən sonra yazılır.

> Bu layihədəki nümunə məlumatlar **süni (şərti)** rəqəmlərdir. Vergi və borc-alacaq (nisyə) uçotu əhatə dairəsində deyil.

## Qovluq quruluşu

```
trackify/
├── README.md
├── app/                      ← işlək tətbiq (brauzerdə, quraşdırma tələb etmir)
│   ├── Trackify.html
│   ├── Trackify-baslat.bat   ← Windows-da işə salmaq üçün buna iki dəfə klikləyin
│   └── Trackify-baslat.ps1
├── data/
│   ├── sample_ledger.csv     ← nümunə (süni) dəftər
│   └── processed_daily.csv   ← 02-ci notebook-un çıxışı
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_evaluation.ipynb
├── src/
│   ├── preprocessing.py      ← CSV oxuma, təmizləmə, maya dəyəri, xərc nümunələri
│   ├── training.py           ← satış modeli + pul çıxışı modeli və keçmişdə yoxlama
│   ├── prediction.py         ← qiymət tövsiyəsi, satış proqnozu, pul çıxışı proqnozu
│   └── experiments.py        ← overfitting yoxlaması: OLS, Ridge və baza, zamana görə sürüşən yoxlama
├── models/                   ← forecast_model.joblib (satış), expense_model.joblib (pul çıxışı)
├── results/
│   ├── figures/              ← qrafiklər
│   └── tables/               ← cədvəllər (CSV)
├── requirements.txt
└── presentation.pdf
```

## 1. Tətbiqi işə salmaq (Python lazım deyil)

**Windows:** `app/` qovluğunda **`Trackify-baslat.bat`** faylına iki dəfə klikləyin. Chrome `http://localhost:8000/Trackify.html` ünvanını özü açır. İşiniz bitəndə qara pəncərəni bağlayın.
(Windows "qorunub" xəbərdarlığı versə: *More info → Run anyway*.)

**Mac / Linux:** `app/` qovluğunda terminalda `python3 -m http.server 8000` yazın, sonra Chrome-da `http://localhost:8000/Trackify.html` açın.

Chrome və ya Edge istifadə edin (səs tanıma üçün). Tətbiqi həmişə eyni ünvandan açın, çünki qeydlər brauzerin yaddaşında ünvana bağlı saxlanır. `Trackify.html` faylını iki dəfə klikləməklə də açmaq olar, amma sorğular bloklana bilər və səhifə bunu xəbərdarlıqla göstərir.

### API açarı (bir dəfə)
Sağ yuxarıda **Ayarlar** → xidməti seçin → açarı yapışdırın → **Açarı yoxla** → **Yadda saxla**.
- **Groq (pulsuz):** açar `console.groq.com/keys` ünvanından. Model şəkil dəstəkləməlidir (`console.groq.com/docs/vision`). Pulsuz planın dəqiqəlik limiti var, qısa gözləmək lazım ola bilər.
- **Claude (ödənişli):** açar `platform.claude.com/settings/keys` ünvanından.

Açar yalnız sizin brauzerdə saxlanır və yalnız seçdiyiniz xidmətə göndərilir.

### İstifadə

Tətbiq qarışıqlığı azaltmaq üçün ayrı bölmələrə bölünüb:
- **İcmal:** bu ayın gəliri, xərci, qalığı və son 14 günün qrafiki.
- **Yeni qeyd:** məlumatı ayrıca **Səslə danış**, **Mətn yaz** və ya **Çek şəkli** üsulu ilə göndərin.
- **Dəftər:** təsdiqlənmiş qeydlərə və CSV yükləməyə baxın.
- **Proqnozlar:** növbəti 30 günün gözlənilən xərcləri.
- **Məhsullar:** maya dəyəri, satış və qazanc cədvəli.

1. **Danış** düyməsinə basıb deyin (məs. "4 banka mürəbbə satdım, bankası 4 manat"), dayandırmaq üçün yenidən basın. Ya da yazın, ya da **Çek şəkli** seçin.
2. **Göndər** → tətbiq nəyi başa düşdüyünü göstərir → **Bəli, yaz**. Səhv başa düşülübsə **Xeyr** deyin, heç nə yazılmır.
3. Nümunə düymələri (xanın altında) formatı göstərir.
4. Maya dəyəri üçün «hazırladım» qeydi verin: "20 banka mürəbbə hazırladım, cəmi xərc 56 manat" → bir bankanın maya dəyəri 2,80 ₼.
5. **CSV** düyməsi dəftəri yükləyir. Bu faylı `data/trackify.csv` adı ilə qoysanız, notebook-lar və `src/` sizin məlumatınızla işləyir.

## 2. Analiz hissəsi (notebooks və src)

Python 3.10+ lazımdır.

```bash
pip install -r requirements.txt
python src/training.py       # modeli öyrədir  → models/, results/tables/metrics.csv
python src/experiments.py    # overfitting yoxlaması → results/tables/experiments.csv
python src/prediction.py     # qiymət tövsiyəsi, 7 günlük satış proqnozu, 30 günlük pul çıxışı → results/tables/
python src/prediction.py --out-days 14   # pul çıxışı proqnozu üçün gün sayını dəyişmək
jupyter lab                  # notebooks/ qovluğundakı 01 → 04 notebook-lar
```

Nümunə məlumatı yenidən yaratmaq: `python src/preprocessing.py`.

**Nə hesablanır**
- **Gəlir / xərc / qalıq:** satışların cəmi, «Xərc» qeydlərinin cəmi, fərqləri (düstur).
- **Maya dəyəri:** «Hazırlanıb» qeydlərindəki ümumi xərc ÷ say (düstur).
- **Qiymət tövsiyəsi:** minimum = maya dəyəri; tövsiyə = maya × 1,40, 10 qəpiyə yuxarı yuvarlaqlaşdırılır (düstur).
- **Satış proqnozu:** Ridge reqressiya, giriş = həftənin günü + trend. Test: son 14 gün, baza = son 7 günün ortası.
- **Pul çıxışı (xərc) proqnozu:** hər xərc maddəsinə son 90 gündə baxılır.
  - *Təkrarlanan* (≥3 ödəniş, aralarındakı günlər demək olar bərabər, məs. aylıq internet): son ödənişdən sonrakı tarixlər × tipik (median) məbləğ.
  - *Qeyri-müntəzəm:* son 90 günün gündəlik orta tempi × gün sayı.
  - Hazırlıq (partiya) xərci ayrıca hesablanır, çünki tətbiqdə «Xərc» kartına daxil deyil.
  - Yoxlama: hər 7 gündən bir yalnız o günə qədərki qeydlərlə növbəti 14 günü proqnozlaşdırıb faktiki ilə müqayisə edir (baza: əvvəlki 14 günün faktiki cəmi). Aralıq = proqnoz ± bu yoxlamadakı orta xəta.
  - Eyni qaydalar `app/Trackify.html`-də də işləyir: «Növbəti 30 gündə gözlənilən xərc» kartı və altındakı cədvəl. Nümunə məlumatda tətbiq və Python eyni nəticə verir (xərc 49,16 ₼).

**Overfitting yoxlaması (`src/experiments.py`)**
- Bir 14 günlük test təsadüfən uğurlu və ya uğursuz ola bilər. Ona görə zamana görə sürüşən yoxlama (TimeSeriesSplit, 5 dəfə) aparılır: hər dəfə yalnız keçmişdə öyrədilir, sonrakı 14 gün test olunur. Təsadüfi qarışdırma yoxdur, çünki məlumat zaman ardıcıllığıdır.
- Müqayisə: baza (son 7 gün), sadə ən kiçik kvadratlar (OLS) və Ridge (alpha = 0,1; 1; 10; 100). Hər model üçün train xətası, test xətası və fərq (test − train) hesablanır.
- Nümunə məlumatda Ridge (alpha = 1) hər iki məhsulda bazadan bir qədər yaxşıdır, cərimənin artırılması train/test fərqini azaldır. Fərqlər kiçikdir və məlumat süni olduğu üçün bu, real dəqiqlik iddiası deyil.
- Sinif balansı və precision-recall təsnifat məsələlərinə aiddir, bu layihə isə reqressiyadır, ona görə tətbiq olunmur.

**Dürüstlük qeydi:** nümunə məlumat süni və qısadır. Satış modeli bazanı hər məhsulda üstələmir (`results/tables/metrics.csv`). Xərc proqnozunun xətası `outflow_metrics.csv`-dədir: nümunədə xərclər müntəzəm qurulduğu üçün proqnoz yaxşı görünür, real xərclər daha dağınıq olacaq və xəta böyüyəcək. Proqnoz keçmiş vərdişi davam etdirir, yeni böyük xərcləri (avadanlıq, təmir) görə bilməz. Bu, boru kəmərinin işlədiyini göstərir, real dəqiqlik haqqında iddia deyil. Real məlumat toplandıqca model yenidən öyrədilməlidir. Satış modeli üçün hər məhsula ən azı 42 günlük satış qeydi lazımdır. Xərc proqnozu daha az qeydlə də işləyir (təkrarlanan ödəniş üçün ≥3 ödəniş), amma dəqiqlik yalnız ~2 aylıq qeyddən sonra ölçülür. Satış modeli keçilsə də qiymət tövsiyəsi və xərc proqnozu işləyir.

## Problemlər və həllər
| Problem | Həll |
|---|---|
| "Failed to fetch" / "NetworkError" | Tətbiqi `Trackify-baslat.bat` ilə açın; reklam bloklayıcını söndürün; internetə baxın |
| "Invalid API Key" | Ayarlar-da **Açarı yoxla**; açarı boşluqsuz yenidən kopyalayın |
| "model does not exist" | `console.groq.com/docs/vision` səhifəsindən şəkil dəstəkləyən model adını Ayarlar-dakı "Model" xanasına yazın |
| "Request too large" / limit | Bir dəqiqə gözləyin; pulsuz planın limiti var |
| Səs işləmir | Chrome/Edge; mikrofona icazə verin (ünvan xanasındakı kilid) |
| Qeydlər yoxa çıxdı | Fərqli ünvandan açmısınız (`file://` ↔ `localhost:8000`) və ya brauzer məlumatı silinib. Vaxtaşırı **CSV** yükləyin |

`presentation.pdf` layihənin təqdimatıdır.
