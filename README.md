# Smart Urban Transit & Fastest-Route ML System

نظام ذكي للتنبؤ بأسرع وسيلة مواصلات وأقرب محطة ركوب مع تجنّب التأخير باستخدام تعلّم الآلة (Machine Learning) — مصمم ليكون نواة متكاملة لمشروع التخرج.

---

## 1. فكرة النظام والهيكلة (System Architecture)

النظام لا يعتمد على المسافة فقط، بل يدمج بين **نموذجين للتعلّم الآلي** ومحرك توصية ذكي:

1. **نموذج التنبؤ بوقت الوصول (ETA & Duration Regressor):**
   - يتنبأ بالوقت الفعلي للرحلة (`actual_duration_min`) لكل وسيلة مواصلات (`Metro`, `BRT`, `Bus`, `Microbus`, `Taxi`) مع حساب التأخير المتوقع (`predicted_delay_min`).
   - تمت مقارنة 5 خوارزميات: `HistGradientBoosting`, `MLP Neural Net`, `Extra Trees`, `Random Forest`, `Ridge Regression`.
2. **نموذج التنبؤ باحتمالية التأخير (Delay Risk Classifier):**
   - يحسب احتمالية حدوث تأخير ملحوظ (> 5 دقائق عن الجدول) لتجنّب الطرق غير المستقرة وقت الذروة أو الأمطار أو الحوادث.
   - تمت مقارنة 4 خوارزميات: `MLP Neural Net`, `HistGradientBoosting`, `Random Forest`, `Logistic Regression`.
3. **محرك اختيار أقرب وسيلة وأسرع طريق (`TransitRecommender`):**
   - يحدد أقرب المحطات لنقطة البداية والوجهة جغرافياً (Haversine Distance + وقت المشي).
   - يشغّل النموذجين على كل وسيلة متاحة (+ المشي المباشر للمسافات القصيرة <= 3.5 كم).
   - يرتّب الخيارات حسب استراتيجية المستخدم:
     - `balanced`: أفضل توازن بين سرعة الوصول وأقل احتمالية تأخير.
     - `fastest`: أسرع وقت وصول متوقع.
     - `most_reliable`: أعلى احتمالية للوصول في الموعد بدون تأخير.
     - `nearest_stop`: أقرب محطة وأقل مسافة مشي.

---

## 2. هيكل المشروع (Project Structure)

```text
ai projest/
├── app.py                     # واجهة تفاعلية بـ Streamlit لعرض المناقشة والنتائج
├── requirements.txt           # المكتبات المطلوبة
├── data/raw/
│   ├── stations.csv           # بيانات المحطات والمواقف متعددة الوسائط
│   └── transit_trips.csv      # 30,000 رحلة تاريخية للتدريب والتقييم
├── models/
│   ├── eta_duration_model.joblib
│   └── delay_risk_model.joblib
├── reports/
│   ├── metrics_summary.json   # جدول مقارنة النماذج ومقاييس الأداء
│   └── figures/               # رسومات بيانية جاهزة لكتاب مشروع التخرج
├── src/
│   ├── config.py              # المسارات والإعدادات
│   ├── geo_utils.py           # حساب المسافات الجغرافية وزمن المشي
│   ├── data_generator.py      # مولّد بيانات واقعية (قابل للاستبدال ببيانات حقيقية)
│   ├── features.py            # هندسة الخصائص (Cyclical Time + Interactions)
│   ├── train.py               # تدريب ومقارنة النماذج وحفظ الرسومات
│   ├── recommender.py         # محرك التوصية واختيار أقرب مواصلة وأسرع طريق
│   └── predict.py             # أداة سطر أوامر للاختبار السريع
└── tests/
    └── test_pipeline.py       # اختبارات آلية شاملة
```

---

## 3. طريقة التشغيل (How to Run)

> ملاحظة: تأكد من استخدام مسار Python المثبّت به المكتبات (مثل Anaconda):

### 1) تدريب النماذج وتوليد الرسومات والتقارير
```powershell
& "C:\Users\AAA\anaconda3\python.exe" -m src.train
```

### 2) اختبار التوصية من سطر الأوامر (CLI)
```powershell
& "C:\Users\AAA\anaconda3\python.exe" -m src.predict --hour 16 --congestion 0.85 --weather rain --strategy balanced
```

### 3) تشغيل الواجهة التفاعلية (Streamlit Dashboard)
```powershell
& "C:\Users\AAA\anaconda3\python.exe" -m streamlit run app.py
```

### 4) تشغيل الاختبارات الآلية
```powershell
& "C:\Users\AAA\anaconda3\python.exe" -m unittest discover -s tests -v
```

---

## 4. كيف تربط النظام ببيانات حقيقية لاحقاً؟

كل ما عليك هو استبدال الملفين في `data/raw/` بنفس الأعمدة:
- `stations.csv`: `station_id, station_name, mode, line_name, lat, lon, avg_headway_min, reliability_score, hub_tier`
- `transit_trips.csv`: نفس الأعمدة الموجودة في `RAW_INPUT_COLUMNS` داخل `src/features.py` بالإضافة إلى `actual_duration_min` و `is_delayed`، ثم إعادة تشغيل `python -m src.train`.
