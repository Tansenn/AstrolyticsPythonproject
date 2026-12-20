# Astrolytics: প্রজেক্ট ওভারভিউ ও ভাইভা গাইড

*CSC 4162 Programming in Python | Final-Term Project | Asef Abdullah (22-49923-3), Tansen Alam Emon (22-49305-3), Md. Jubaer Amin Jishan (22-49265-3)*


## ১. প্রজেক্ট এক নজরে

**Astrolytics Desktop** আমাদের mid-term-এর Tkinter অ্যাপ। এতে near-Earth asteroid-এর রেকর্ড রাখা, খোঁজা, watchlist, NumPy statistics, Matplotlib chart আর একটা orbital map ছিল। Final term-এ আমরা এর ওপর পুরো Data Science workflow বসিয়েছি: NASA-র ৪৩,০০০ asteroid-এর ডেটা, cleaning, EDA, ৫টা ML model, K-Means clustering, আর সেরা model-টা অ্যাপের ভেতরেই **Hazard Predictor** হিসেবে।

**আমাদের প্রশ্ন:** NASA যে asteroid-কে “potentially hazardous” বলে, সেই flag কি শুধু asteroid-এর orbit আর size দেখে predict করা যায়? আর কোন বৈশিষ্ট্য সবচেয়ে বেশি কাজ করে?

**এক লাইনের উত্তর:** হ্যাঁ, কিছুটা। Random Forest দিয়ে F1 ০.৫৮ আর ROC-AUC ০.৯৭ পাওয়া গেছে। Size (H) সবচেয়ে বড় ভূমিকা রাখে। Size ছাড়া শুধু orbit দিয়ে F1 নেমে যায় প্রায় ০.২৪-এ।


> খেয়াল রাখবেন: এটা impact বা সংঘর্ষের পূর্বাভাস নয়। Model শুধু NASA-র catalog flag নকল করতে শেখে। অ্যাপের প্রতিটা স্ক্রিনে লেখা আছে “Educational tool, not a hazard warning system”।


### Mid-term থেকে Final-term: কী নতুন


|  | Mid-term | Final-term extension |
|---|---|---|
| ডেটা | ১৫টা sample record, প্রতিটায় একটা flyby | ৪৩,০০০ asteroid, orbit সহ (NASA NeoWs catalog) |
| বিশ্লেষণ | বর্ণনামূলক statistics, সাধারণ rule দিয়ে “unusual” বের করা | Cleaning, EDA, ৩৩টা preprocessing trial, ৫টা ML model, K-Means |
| Chart | Matplotlib chart (record-এর) | Seaborn EDA + অ্যাপের ভেতরে live chart |
| Prediction | ছিল না | Random Forest, অ্যাপের ভেতরে Hazard Predictor |


## ২. প্রয়োজনীয় ধারণা (সহজ ভাষায়)


| শব্দ | মানে |
|---|---|
| AU | Earth থেকে Sun-এর গড় দূরত্ব (প্রায় ১৫ কোটি কিমি)। |
| H (absolute magnitude) | Asteroid-এর উজ্জ্বলতার মাপ। H যত ছোট, asteroid তত বড়। H ≤ 22 মোটামুটি বড় asteroid বোঝায়। |
| Orbit-এর বৈশিষ্ট্য | Semi-major axis (গড় দূরত্ব), eccentricity (কক্ষপথ কতটা লম্বাটে, ০ মানে বৃত্ত), inclination (কক্ষপথের কাত)। |
| Perihelion / Aphelion | Sun-এর সবচেয়ে কাছের / সবচেয়ে দূরের বিন্দু। |
| MOID | Earth-এর orbit আর asteroid-এর orbit-এর মধ্যে সবচেয়ে কাছের দূরত্ব। |
| NASA-র নিয়ম | MOID ≤ 0.05 AU **এবং** H ≤ 22 হলে asteroid “potentially hazardous”। |
| Orbit group | Atira (পুরো orbit Earth-এর ভেতরে), Aten, Apollo (Earth-এর orbit পার করে), Amor (কাছে আসে কিন্তু পার করে না)। |
| Feature ও label | Feature = model-কে দেওয়া তথ্য (যেমন H, inclination)। Label = যা predict করতে চাই (is_potentially_hazardous)। |
| Train / test split | ডেটার ৮০% model শেখায়, ২০% শেষে পরীক্ষায়। Stratified মানে দুই ভাগেই hazardous-এর হার সমান রাখা। |
| Cross-validation | Train ডেটাকে ৫ ভাগ করে ঘুরিয়ে ঘুরিয়ে পরীক্ষা করা, যাতে test set না ছুঁয়েই model বা সেটিং বাছা যায়। |
| Data leakage | এমন তথ্য model পেয়ে যাওয়া যা বাস্তবে তখন থাকত না (বা label-এর ভেতরের অংশ), ফলে স্কোর মিথ্যা ভালো দেখায়। |
| Overfitting | Model train ডেটা মুখস্থ করে ফেলে, নতুন ডেটায় খারাপ করে। Train আর test স্কোরের বড় ফাঁক এর লক্ষণ। |
| Class imbalance / class weight | Hazardous মাত্র ৬.৪%। Class weight ছোট class-এর ভুলকে বেশি শাস্তি দেয়, যাতে model তাকে উপেক্ষা না করে। |
| Pipeline | Scaler আর model একসাথে বাঁধা। Cross-validation-এ scaler প্রতিবার শুধু train অংশ থেকে শেখে। |
| Scaler | Feature-গুলোকে একই মাপে আনা (আমরা PowerTransformer নিয়েছি)। |
| Hyperparameter / GridSearch | Model শেখার আগের সেটিং (যেমন গাছের গভীরতা)। GridSearch অনেক সংমিশ্রণ চেষ্টা করে সেরাটা বাছে। |


## ৩. প্রজেক্ট কীভাবে সাজানো ও চালাতে হয়


### চালানোর নিয়ম

- **ইনস্টল:** `python -m pip install -r requirements.txt` (Windows-এ setup.bat ডাবল ক্লিক করলেও হয়)। দরকারি package: numpy, pandas, matplotlib, seaborn, scikit-learn (১.২ বা তার বেশি), joblib। Tkinter Python-এর সাথেই আসে (Linux-এ `sudo apt install python3-tk` লাগতে পারে)।
- **চালানো:** `python main.py`। এটাই একমাত্র entry point। প্রথমে ML pipeline চলে (ছবি এক এক করে পপ-আপ হয় আর সেভ হয়), তারপর অ্যাপ খোলে।
- **কেন subprocess:** main.py ml/ ফোল্ডারের প্রতিটা স্ক্রিপ্ট আলাদা প্রসেস হিসেবে চালায়। কোনো ধাপ ফেল করলে সেটা লিখে রাখে, কিন্তু অ্যাপ তবু খোলে।
- **Reproducible:** সব random জায়গায় seed = ৪২, তাই বারবার চালালে একই ফল আসে। আমরা আলাদা Python আর scikit-learn ভার্সনে পুরো pipeline আবার চালিয়ে সব metric হুবহু মিলিয়েছি।

| কমান্ড | কী করে |
|---|---|
| python main.py | দ্রুত pipeline (প্রায় ১ মিনিট + ছবি বন্ধ করার সময়), তারপর অ্যাপ |
| python main.py --full | ৫টা model train ও তুলনা সহ (আরও প্রায় ৪ মিনিট) |
| python main.py --everything | full + ৩৩টা preprocessing trial + “H ছাড়া” পরীক্ষা (১০–২০ মিনিট) |
| python main.py --no-show | ছবি পপ-আপ না করে শুধু সেভ করে |
| python main.py --skip-ml | pipeline বাদ দিয়ে সরাসরি অ্যাপ (start_app_only.bat-ও একই) |


### pipeline-এর ধাপ


| স্ক্রিপ্ট | কী করে | কোন mode-এ |
|---|---|---|
| 00_data_cleaning_eda.py | NASA catalog পড়ে, সমস্যা (placeholder, ফাঁকা মান) খুঁজে cleaning | সব mode |
| 00c_eda_seaborn.py | Seaborn দিয়ে EDA, processed ডেটাসেট সেভ | সব mode |
| 00b_preprocessing_experiments.py | ৩৩টা preprocessing trial | শুধু --everything |
| 01–05 (পাঁচটা model) | Logistic, Decision Tree, Random Forest, Gradient Boosting, KNN: একই split-এ train ও test | --full, --everything |
| 06_compare_models.py | তুলনার টেবিল, bar chart, ROC/PR curve | --full, --everything |
| 01–05 ও 06 `--no-h` | H ছাড়া একই পরীক্ষা (size-এর গুরুত্ব মাপতে) | শুধু --everything |
| 08_orbit_clusters.py | K-Means clustering (label ছাড়া) | সব mode |
| 07_train_final_model.py | অ্যাপের জন্য Random Forest train করে models/ ফোল্ডারে সেভ | সব mode |
| 09_show_saved_results.py | সব ছবি figures/ ফোল্ডারে জড়ো করে | সব mode |

মোট ধাপ: quick mode-এ ৫টা, --full-এ ১১টা, --everything-এ ১৮টা।


### ফোল্ডার ও আউটপুট


| ফোল্ডার | ভেতরে কী |
|---|---|
| app/ | ডেস্কটপ অ্যাপ: gui, manager, asteroid, validation, analysis, nasa_api, ml_service, ml_window |
| ml/ | ডেটা সায়েন্স pipeline আর তার নোট। ml/results/ ফোল্ডারে সব টেবিল, JSON, ভবিষ্যদ্বাণীর CSV আর ছবি |
| data/ | raw catalog (ml_asteroid_catalog.csv, ৪৩,০০০ row), processed ডেটা (data/processed/), mid-term-এর ডেমো রেকর্ড (asteroids.json, watchlist.json) |
| models/ | train করা model (hazard_model.joblib) আর model_card.json (কোন ফিচার, কোন ভার্সন, test স্কোর) |
| figures/ | pipeline-এর বানানো সব ছবি, ভাগ করা: eda, with_H, orbit_only, preprocessing, clusters |
| tools/ | NASA/JPL থেকে ডেটা সংগ্রহের স্ক্রিপ্ট (ml_dataset_import.py হলো ৪৩,০০০ asteroid-এর crawl) |
| docs/ | PROJECT_GUIDE, PROJECT_SUMMARY, PROBLEM_DEFINITION, DATA_SOURCES, FINDINGS, APP_USER_GUIDE |


## ৪. Mid-term অ্যাপ ভেতরে কীভাবে কাজ করে

অ্যাপের মূল কাজ asteroid-এর রেকর্ড রাখা। প্রতিটা রেকর্ডে ৬টা তথ্য: ID, নাম, ব্যাস (মিটার), গতি (কিমি/সেকেন্ড), Earth থেকে মিস দূরত্ব (কিমি) আর approach-এর তারিখ। প্রতি asteroid-এর শুধু একটা flyby আছে, কোনো orbit নেই। এই ফাঁক ভরাতেই final-term-এর extension।


| ফাইল | কাজ |
|---|---|
| app/asteroid.py | Asteroid ক্লাস। size_category(): ৫০ মিটারের কম = Small, ৫০–৩০০ = Medium, ৩০০-র বেশি = Large |
| app/manager.py | AsteroidManager: add, update, delete, search, view_all, watchlist, NASA থেকে আসা রেকর্ড merge, SQLite-এ load ও save |
| app/validation.py | ইনপুট যাচাই: ID ও নাম ফাঁকা না, ব্যাস/গতি/দূরত্ব ০-র বেশি সংখ্যা, তারিখ বাস্তব YYYY-MM-DD, ID ডুপ্লিকেট না |
| app/analysis.py | NumPy statistics (average, min, max, median, std), “unusual” নিয়ম, size অনুযায়ী গণনা |
| app/nasa_api.py | NASA NeoWs feed থেকে আজ থেকে পরের ৭ দিনের asteroid আনে। API key পরিবেশ চলক বা .env-এর NASA_API_KEY থেকে, না থাকলে DEMO_KEY। নেটওয়ার্ক বা HTTP ভুল (যেমন ৪২৯ limit) সুন্দর বার্তায় দেখায় |
| app/gui.py | Tkinter-এর পুরো UI: orbit map, table, editor, বাটন, আলাদা window-গুলো |
| app/ml_service.py, app/ml_window.py | final-term: model লোড, prediction আর ML Insights window |


### ডেটা সংরক্ষণ (SQLite)

- ফাইল: data/astrolytics.db, প্রথমবার অ্যাপ চালালে তৈরি হয়। তিনটা table: **asteroids** (৬ column, asteroid_id PRIMARY KEY), **watchlist** (asteroid_id, FOREIGN KEY, ON DELETE CASCADE, মানে asteroid মুছলে watchlist থেকেও মুছে যায়), **app_metadata**।
- প্রথমবার asteroids.json আর watchlist.json থেকে ডেমো রেকর্ড (১৫টা asteroid, ৩টা watchlist) একবার ডেটাবেসে ঢোকে। metadata-র `legacy_json_imported` চিহ্ন দেখে আর দ্বিতীয়বার ঢোকে না।
- ফাইল নষ্ট বা ফাঁকা থাকলে অ্যাপ ক্র্যাশ না করে বার্তা দেখায়।

### অ্যাপের স্ক্রিন ও বাটন

- **উপরে:** রেকর্ড, watchlist আর Large asteroid-এর সংখ্যা। বাটন: NASA NEXT 7 DAYS, SAVE DATA।
- **ORBITAL MAP:** প্রতিটা বিন্দু একটা asteroid। রং = আকার (সবুজ Small, হলুদ Medium, লাল Large), বৃত্ত = watchlist-এ আছে। বিন্দুতে ক্লিক করলে টেবিলের সারি নির্বাচিত হয়। (মানচিত্রে কোণ = তারিখ, ব্যাসার্ধ = miss distance, স্কেল ঠিক না।)
- **ASTEROID RECORDS:** টেবিল আর SEARCH বক্স। **RECORD EDITOR:** ADD, UPDATE, CLEAR। সারি বাছলে ফর্মে ভরে যায়, তখন ID বদলানো যায় না।
- **ACTIONS:** DELETE, ADD TO WATCHLIST, VIEW WATCHLIST, SHOW SUMMARY, SHOW UNUSUAL ASTEROIDS, SHOW DATA VISUALIZATION, ML INSIGHTS: HAZARD PREDICTOR।
- **SHOW SUMMARY:** NumPy দিয়ে ব্যাস, গতি, miss distance-এর average, min, max, median ও standard deviation, আর Small/Medium/Large-এর সংখ্যা।
- **SHOW UNUSUAL ASTEROIDS:** গতি বা ব্যাস গড়ের চেয়ে ১.৫ standard deviation বেশি হলে, অথবা miss distance গড়ের ৫%-এর কম হলে asteroid চিহ্নিত হয়, কারণসহ। ১৫টার মধ্যে ৮টা চিহ্নিত হয়।
- **SHOW DATA VISUALIZATION:** ৬টা live chart (আকার অনুযায়ী pie, গতি, ব্যাস, miss distance, গতি বনাম দূরত্ব, বছর অনুযায়ী সংখ্যা), Matplotlib-এর toolbar দিয়ে zoom ও save। টিক বক্স ১০০ কিমি/সেকেন্ডের বেশি অবাস্তব গতির সারি লুকায়।
- **NASA NEXT 7 DAYS:** NASA থেকে আনা রেকর্ড ডেটাবেসে merge হয়: নতুন ID যোগ হয়, আগে থেকে থাকা ID NASA-র মানে হালনাগাদ হয়। কতগুলো যোগ, হালনাগাদ আর অবৈধ বলে বাদ গেল তা দেখায়।
- নিচে সবসময় লেখা থাকে: Educational tool, not a hazard warning system।

> ডেমো ডেটায় `python` নামে একটা পরীক্ষামূলক রেকর্ড আছে (গতি ৪০০ কিমি/সেকেন্ড, যা অবাস্তব)। এটা mid-term-এর sample ডেটার অংশ। চার্টের টিক বক্স আর unusual নিয়ম এই ধরনের মান ধরার জন্য।


## ৫. ডেটা ও cleaning

- **উৎস:** NASA NeoWs catalog (api.nasa.gov, NASA/JPL CNEOS)। আমরা resumable importer (tools/ml_dataset_import.py) দিয়ে পাতা ধরে ধরে নামিয়েছি।
- **আকার:** ৪৩,০০০ asteroid, ১৪টা column। NASA-র API আজ দেখাচ্ছে মোট ৬৩,৪৩৭টা, অর্থাৎ আমরা প্রায় দুই-তৃতীয়াংশ নিয়েছি (partial crawl)।
- **Target:** is_potentially_hazardous। মাত্র **৬.৪%** hazardous (imbalanced)। সবসময় “না” বললেও accuracy ৯৩.৬% হয়, তাই accuracy দিয়ে বিচার করিনি, F1 দিয়ে করেছি।
- **Cleaning:** ১৬৮টা row-এ H = 99.99 (NASA-র “অজানা” placeholder) আর ১১টায় H নেই। মোট ১৭৯টা বাদ দিয়ে **৪২,৮২১** row। কোনো duplicate নেই। ৪১৬টা row-এ data_arc_days নেই, median দিয়ে ভরেছি, কিন্তু কোনো model এটা ব্যবহার করে না।
- **Extreme value:** Semi-major axis ২,৯৪৬ AU পর্যন্ত যায়, তাই log নিয়েছি।
- **Processed ডেটা:** data/processed/ml_asteroid_catalog_clean.csv (৪২,৮২১ row, ১৭ column)।

### যে column ইচ্ছা করে বাদ দিয়েছি


| Column | কেন বাদ |
|---|---|
| is_sentry_object | NASA-র একই বিশ্লেষণ থেকে আসে, label-এর সাথে জড়িয়ে আছে (leakage-এর ঝুঁকি)। |
| data_arc_days | কতদিন ধরে asteroid দেখা হয়েছে তা বলে, orbit নয়। বড় বা কাছের asteroid বেশিদিন দেখা হয়, তাই label-এর সাথে correlation (০.২৯) আছে। এটা observation effect। |
| diameter_min/max_km | H থেকেই হিসাব করা, নতুন তথ্য নেই। |
| orbital_period_days | Semi-major axis-এর সাথে correlation ০.৯৯। |
| id / name | শুধু পরিচয়, model-এর কাজে লাগে না। |


### যে feature বানিয়েছি

- **Perihelion** = a × (1 − e)।
- **radial_gap_au:** asteroid-এর orbit Earth-এর orbit-এর কতটা বাইরে বা ভেতরে থাকে। ০ মানে orbit ওভারল্যাপ করে। এটা NASA-র MOID-এর সস্তা বিকল্প।
- **h_le_22:** H ≤ 22 হলে ১, না হলে ০ (NASA-র size rule)।
- **log_semi_major_axis:** বড় মানের প্রভাব কমাতে।
- **Final ৬টা feature:** inclination, perihelion, log semi-major axis, H, h_le_22, radial gap। (Eccentricity ছাঁটাই হয়েছে, কারণ তার তথ্য perihelion আর axis-এ আছে।)
- Feature বানানোর কোড একটাই ফাইলে (ml/features.py), যাতে training আর অ্যাপ হুবহু একই ফর্মুলা ব্যবহার করে।

## ৬. EDA-র মূল আবিষ্কার

- **Size সবচেয়ে বড় সূত্র:** hazardous asteroid-এর ৯৮.৮% (২,৭২৭ / ২,৭৫৯টা)-এর H ≤ 22। H-এর সাথে flag-এর Spearman correlation −০.৩১, সব variable-এর মধ্যে সবচেয়ে শক্তিশালী।
- **Orbit group অনুযায়ী hazardous হার:** Apollo ৯.৭% (২৪,২৪১টা), Aten ৬.৩% (৩,৪৪৬টা), Amor ১.২% (১৫,০৯২টা)। Atira ২১.৪% কিন্তু মাত্র ৪২টা asteroid-এর মধ্যে ৯টা, তাই ওই সংখ্যায় ভরসা করি না।
- Hazardous asteroid-এর perihelion সাধারণত ছোট, eccentricity বেশি। Inclination দিয়ে দুই class প্রায় আলাদা করা যায় না।
- **Imbalance:** ৬.৪% hazardous। এজন্য class weight ব্যবহার করেছি আর metric হিসেবে F1 নিয়েছি।

## ৭. Preprocessing: ৩৩টা trial (trial and error)

Instructor বলেছিলেন trial and error করে preprocessing ঠিক করতে। তাই ml/00b_preprocessing_experiments.py ৫টা ধাপে ৩৩টা trial চালায়। প্রতিটা trial **শুধু train ডেটায়** ৩-fold cross-validation দিয়ে মাপা হয়, test set ছোঁয়া হয় না। কোনো option তখনই নেওয়া হয় যখন ৫টা model-এর গড় F1 অন্তত ০.০০৩ বাড়ে।


| ধাপ | কী পরীক্ষা | জয়ী |
|---|---|---|
| ১ (৬টা trial) | Scaler: none, standard, minmax, robust, quantile, power | power (PowerTransformer) |
| ২ (৩টা) | Orbit size: raw, log, clipped+log | log |
| ৩ (১২টা) | নতুন feature যোগ (forward selection) | h_le_22, radial_gap |
| ৪ (৮টা) | Feature বাদ দেওয়া | eccentricity বাদ |
| ৫ (৪টা) | Imbalance: none, class weight, oversample, undersample | class weight |

- **বাদ দেওয়া হয়েছে ইচ্ছা করে:** data_arc_days আর is_sentry_object (trial log-এ লাল দাগে দেখানো আছে)।
- **Oversampling কেন নেইনি:** GridSearchCV-এর ভেতরে row কপি হয়ে train আর validation দুই fold-এই চলে যায়, মানে leakage হয়। ঠিকভাবে করতে imbalanced-learn লাগত। লাভও ছিল মাত্র ০.০০৭।

### Test F1: trial-এর আগে ও পরে (সৎ ছবি)


|  | Logistic Reg. | KNN | Grad. Boosting | Decision Tree | Random Forest |
|---|---|---|---|---|---|
| আগে | 0.401 | 0.517 | 0.544 | 0.551 | 0.604 |
| পরে | 0.545 | 0.556 | 0.550 | 0.542 | 0.582 |
| পরিবর্তন | +0.144 | +0.039 | +0.006 | −0.009 | −0.022 |


> মনে রাখুন: Simple model (Logistic, KNN) অনেক লাভবান হয়েছে, কারণ আমরা তাদের হাতে threshold-এর মতো feature (h_le_22, radial_gap) তুলে দিয়েছি। Tree model আপনা থেকেই এসব threshold খুঁজে নেয়, তাই তাদের লাভ হয়নি। Random Forest একটু নেমেছে কারণ search-টা ৫টা model-এর গড় ভালো করার জন্য, শুধু forest-এর জন্য না। এটা আমরা লুকাইনি।


## ৮. Model পরিচিতি


| Model | কীভাবে কাজ করে | কেন রেখেছি | Tuning ও ফল |
|---|---|---|---|
| Logistic Regression (base) | Feature-গুলোর ওজনসহ যোগফল, তারপর sigmoid দিয়ে ০–১ probability। | সবচেয়ে সহজ ভালো model। বাকিদের একে হারাতে হবে। | PowerTransformer + class weight, tuning নেই। F1 0.545, recall 0.978 |
| Decision Tree | হ্যাঁ/না প্রশ্নের গাছ, যেমন “H ≤ 22?”। | ব্যাখ্যা করা সহজ, আঁকা যায়। | depth আর min_samples_leaf tune। F1 0.542, ROC-AUC 0.839 |
| Random Forest | ২০০টা গাছ আলাদা নমুনায় শেখে, সবাই ভোট দেয় (bagging)। | একটা গাছের অস্থিরতা কমে, scaling লাগে না। | depth=None, min_samples_leaf=5, balanced_subsample। F1 **0.582**, recall 0.851 |
| Gradient Boosting | গাছ একটার পর একটা, প্রতিটা আগেরগুলোর ভুল ঠিক করে (boosting)। | Tabular ডেটায় সাধারণত শক্তিশালী। sklearn-এর HistGradientBoosting। | learning rate 0.1, 200 iter, 31 leaf। F1 0.550, recall 0.966 |
| KNN | সবচেয়ে কাছের ১১টা asteroid-এর ভোট (কাছেরটার ওজন বেশি)। | ভিন্ন ধরনের model (দূরত্বভিত্তিক)। | K আর weights tune। F1 0.556, precision 0.679, recall 0.471 |
| K-Means (unsupervised) | Label না দেখে orbit-এর আকার দেখে দল বানায়। | প্রাকৃতিক দল আছে কিনা দেখতে। | k=3 (silhouette 0.39)। ARI 0.03 |

- সব model একই cleaned ডেটা, একই stratified ৮০/২০ split (seed 42) আর ৫-fold GridSearchCV (scoring = F1) ব্যবহার করে। Train ৩৪,২৫৬, test ৮,৫৬৫ (এর মধ্যে ৫৫২টা hazardous)।
- Scaler শুধু Logistic আর KNN-এ লাগে, কারণ এরা feature-এর মাপের ওপর নির্ভরশীল। Tree-ভিত্তিক model-এ লাগে না।
- KNN-এর class weight option নেই, তাই recall কম।

## ৯. Metric বোঝা


| Metric | মানে | আমাদের জন্য |
|---|---|---|
| Precision | Model যাদের hazardous বলল, তাদের কত শতাংশ সত্যিই hazardous। | Random Forest-এ 0.442: ১০০টা flag-এর প্রায় ৫৬টা NASA-র flag না। |
| Recall | আসল hazardous-দের কত শতাংশ model ধরতে পারল। | Random Forest-এ 0.851: ৫৫২টার মধ্যে ৪৭০টা ধরেছে। |
| F1 | Precision আর recall-এর মিলিত মাপ (harmonic mean)। | মূল metric, কারণ class imbalanced। |
| ROC-AUC | Model asteroid-গুলোকে ঠিকভাবে সাজাতে পারে কিনা (threshold ছাড়া)। | 0.969। র‍্যাঙ্কিং খুব ভালো। |
| PR-AUC | Imbalanced ডেটায় precision–recall বক্ররেখার নিচের ক্ষেত্রফল। | 0.682 |
| Accuracy | মোট সঠিক উত্তরের হার। | বিভ্রান্তিকর: সবসময় “না” বললেও ৯৩.৬%। |

**Random Forest-এর confusion matrix (test set):** সত্যিকারের not hazardous ৮,০১৩টার মধ্যে ৭,৪২০ ঠিক (TN), ৫৯৩টা ভুল alarm (FP)। সত্যিকারের hazardous ৫৫২টার মধ্যে ৪৭০ ধরা (TP), ৮২টা মিস (FN)।


## ১০. ফলাফল ও মূল সিদ্ধান্ত


| Model | Precision | Recall | F1 | ROC-AUC | F1-এর ৯৫% সীমা* |
|---|---|---|---|---|---|
| **Random Forest** | 0.442 | 0.851 | **0.582** | 0.969 | 0.553 – 0.607 |
| KNN | 0.679 | 0.471 | 0.556 | 0.954 | 0.518 – 0.594 |
| Gradient Boosting | 0.384 | 0.966 | 0.550 | 0.967 | 0.523 – 0.576 |
| Logistic Regression | 0.378 | 0.978 | 0.545 | 0.959 | 0.518 – 0.571 |
| Decision Tree | 0.431 | 0.730 | 0.542 | 0.839 | 0.511 – 0.572 |

*Test set-এ bootstrap (১,০০০ বার) দিয়ে নেওয়া। এটা আমরা training-এর পরে যোগ করেছি।

- **সেরা model:** Random Forest। কারণ সবচেয়ে ভালো F1, সবচেয়ে ভালো cross-validated F1 (0.586), আর precision–recall-এর ভালো ভারসাম্য। অ্যাপে এটাই ব্যবহার হচ্ছে।
- **কিন্তু সাবধান:** test set-এ hazardous মাত্র ৫৫২টা, তাই প্রতিটা F1-এ প্রায় ±০.০৩ অনিশ্চয়তা। Forest অন্য তিনটার (Gradient Boosting, Logistic, Tree) চেয়ে স্পষ্টভাবে এগিয়ে (প্রায় +০.০৩ থেকে +০.০৪), কিন্তু **KNN-এর চেয়ে এগিয়ে থাকা statistically পরিষ্কার না**। তাই “সামান্য সেরা” বলা নিরাপদ।
- **Error-এর ধরন আলাদা:** Logistic আর Gradient Boosting প্রায় সব hazardous ধরে (recall 0.97) কিন্তু অনেক false alarm দেয়। KNN উল্টো: precision বেশি, recall কম।
- **Size ছাড়া:** সব model-এর F1 ~0.54–0.58 থেকে নেমে **0.22–0.25** (Random Forest 0.243)।
- **Random Forest-এর feature importance:** H 0.38, h_le_22 0.31, radial gap 0.12, perihelion 0.12, inclination 0.04, log axis 0.03। মানে size-সম্পর্কিত দুটো মিলে প্রায় ৭০%।
- **Clustering:** K-Means k=3, silhouette 0.39। Cluster-গুলো Atira/Aten/Apollo/Amor-এর সাথে মেলে না (Adjusted Rand Index 0.03)। কারণ ওই group-গুলো Earth-এর orbit-এর সাপেক্ষে সংজ্ঞায়িত, আর cluster orbit-এর আকার দেখে বানানো। High-inclination cluster-এ hazardous ৮.৯%, ছোট/কম-inclination cluster-এ ৩.৬%।

## ১১. সীমাবদ্ধতা

- **Label একটা rule:** NASA-র flag MOID আর H-এর নির্দিষ্ট ফাংশন। আমরা তাই অজানা কিছুর পূর্বাভাস দিচ্ছি না, একটা জানা rule কাছাকাছি নকল করছি। h_le_22 সেই rule-এর অর্ধেক মডেলকে দিয়ে দেয়। H একটা input, label নয়, তাই এটা leakage নয়।
- **Orbital angle নেই:** MOID হিসাব করতে ascending node আর argument of perihelion লাগে, আমাদের catalog-এ নেই। radial gap শুধু মোটামুটি বিকল্প। এটাই F1 ~০.৬-এ আটকে থাকার প্রধান কারণ।
- **Partial crawl:** ৪৩,০০০ / ৬৩,৪৩৭। API কোন ক্রমে পাতা দেয় আমরা জানি না, তাই এটা random sample কিনা নিশ্চিত না। পুরো catalog-এ ফল একটু অন্যরকম হতে পারে।
- **একটাই split:** সব স্কোর একটা train/test split থেকে। Threshold ০.৫ tune করা হয়নি (test set-এ ০.৬ দিলে F1 ~০.৬০ হয়, কিন্তু সেটা test দেখে বাছা, তাই আশাবাদী সংখ্যা)।
- **অ্যাপে মুখস্থ asteroid:** অ্যাপে যে asteroid বাছলে model NASA-র সাথে মিলে যায়, সেগুলো বেশিরভাগই training ডেটায় ছিল। একদম নতুন asteroid-এ এত ভালো নাও হতে পারে।
- অ্যাপের ১৫টা sample record-এর মধ্যে ৮টা catalog-এ পাওয়া যায়, বাকিগুলো আমাদের ৪৩,০০০-এর মধ্যে নেই।

## ১২. Model অ্যাপে কীভাবে যুক্ত

- **app/ml_service.py:** trained Random Forest (models/hazard_model.joblib) আর model_card.json লোড করে। ব্যবহারকারীর দেওয়া চারটা সংখ্যা (semi-major axis, eccentricity, inclination, H) থেকে ml/features.py-র একই ফর্মুলায় ৬টা feature বানায়, তারপর probability আর label দেয় (label ঠিক হয় model.predict() দিয়ে, ডিফল্ট ০.৫ সীমা)।
- **ফল যা দেখায়:** hazardous হওয়ার সম্ভাবনা (শতাংশ আর বার), orbit group (Atira/Aten/Apollo/Amor), perihelion, aphelion, H ≤ ২২ কিনা, আর catalog থেকে বাছলে NASA-র আসল flag, সাথে model মিলছে কিনা।
- **app/ml_window.py:** ৪টা ট্যাব। HAZARD PREDICTOR (চারটা সংখ্যা লেখা, USE SELECTED ASTEROID, FILL EXAMPLE ORBIT, PREDICT), MODEL COMPARISON (৫টা model-এর precision/recall/F1 আর H সহ-ছাড়া F1), DATA INSIGHTS (class balance, size histogram, orbit group অনুযায়ী হার, feature importance), ABOUT & LIMITS (model কী করে আর কী পারে না)।
- **লোডিং:** model লোড একটা আলাদা thread-এ হয়, যাতে window আটকে না যায়। শেষ হলে UI আপডেট হয়।
- **ইনপুট যাচাই:** সংখ্যা কিনা, সীমার ভেতরে কিনা (eccentricity ০–০.৯৯৯, H ৫–৩৫), আর orbit Sun-এর ভেতর দিয়ে যায় কিনা (a × (১ − e) ধনাত্মক হতে হবে)।
- **ভার্সন মিল:** model যে scikit-learn ভার্সনে train হয়েছে তা model_card-এ লেখা। অন্য ভার্সন হলে অ্যাপ নিজে 07_train_final_model.py চালিয়ে model আবার train করে নেয়।
- **অ্যাপের asteroid ও catalog:** অ্যাপের ১৫টা রেকর্ডের মধ্যে ৮টা আমাদের ৪৩,০০০-এর catalog-এ আছে। যে asteroid catalog-এ নেই, সেটার জন্য হাতে orbit লিখতে হয়।

## ১৩. কোর্সের চাহিদা বনাম প্রজেক্ট

Final-term PDF-এর ৮টা মূল্যায়নের অংশ (মোট ৪০ নম্বর) আর প্রজেক্টের কোন অংশ তা পূরণ করে:


| চাহিদা (নম্বর) | প্রজেক্টে কোথায় |
|---|---|
| সমস্যার সংজ্ঞা ও extension (৪) | docs/PROBLEM_DEFINITION.md; ML Insights window। সমস্যা: NASA-র hazardous flag কি orbit আর size থেকে predict করা যায় |
| ডেটা সংগ্রহ ও বোঝা (৫) | tools/ml_dataset_import.py (NASA crawl), docs/DATA_SOURCES.md, ml/results/eda/data_understanding.txt |
| Cleaning ও প্রস্তুতি (৫) | ml/common.py, ml/features.py, ml/00_data_cleaning_eda.py, data/processed/ |
| EDA ও visualization (৮) | ml/00_data_cleaning_eda.py, ml/00c_eda_seaborn.py, figures/eda/, অ্যাপের Data Insights ট্যাব |
| বিশ্লেষণ/model ও মূল্যায়ন (৮) | ml/00b থেকে ml/08, ml/results/, অ্যাপের Model Comparison ট্যাব |
| ফলাফল ব্যাখ্যা (৪) | docs/FINDINGS.md, ABOUT & LIMITS ট্যাব |
| রিপোর্ট ও কোডের মান (৩) | README, requirements.txt, মন্তব্যসহ কোড, fixed seed ৪২ |
| উপস্থাপনা ও ডেমো (৩) | শ্রেণিকক্ষে উপস্থাপনা |

জমা দিতে হয়: ৭ পৃষ্ঠার মধ্যে PDF রিপোর্ট, source code, আর dataset (raw ও processed দুটোই)। রিপোর্ট আলাদা ফাইল, প্রজেক্ট ফোল্ডারের ভেতরে নেই।


## ১৪. সম্ভাব্য ভাইভা প্রশ্ন ও উত্তর

উত্তরগুলো মুখস্থ না করে বুঝে নিজের ভাষায় বলুন। প্রতিটা ছোট রাখা হয়েছে যাতে মুখে বলা যায়।


### ক. সমস্যা ও এক্সটেনশন


**প্রশ্ন 1: এই প্রজেক্ট mid-term অ্যাপের সাথে কীভাবে যুক্ত?**

উত্তর: Mid-term অ্যাপে প্রতি asteroid-এর একটাই flyby ছিল, orbit ছিল না। আমরা একই অ্যাপে ML Insights window যোগ করেছি। অ্যাপের কোনো asteroid বাছলে catalog থেকে তার orbit খুঁজে model দিয়ে hazardous কিনা বলা যায়। তাই এটা আলাদা প্রজেক্ট নয়, অ্যাপের extension।


**প্রশ্ন 2: তোমাদের সমস্যাটা কী?**

উত্তর: NASA-র “potentially hazardous” flag কি শুধু orbit আর size থেকে predict করা যায়, আর কোন property সবচেয়ে গুরুত্বপূর্ণ। অ্যাপে ব্যবহারকারী দেখতে পেত না কেন একটা asteroid hazardous বা না, এই ফাঁকটা ভরাতে চেয়েছি।


**প্রশ্ন 3: Potentially hazardous মানে কী? এটা কি asteroid Earth-এ আঘাত করবে?**

উত্তর: না। NASA-র নিয়মে MOID ≤ 0.05 AU এবং H ≤ 22 হলে asteroid-কে “potentially hazardous” বলা হয়। এটা orbit আর size-এর শ্রেণিবিভাগ, সংঘর্ষের পূর্বাভাস নয়। আমাদের model-ও শুধু ওই শ্রেণিবিভাগ নকল করে।


**প্রশ্ন 4: কোন কোন analytical question তোমরা উত্তর দিয়েছ?**

উত্তর: সাতটা: (১) class কতটা imbalanced, (২) size-এর সাথে flag-এর সম্পর্ক, (৩) কোন orbit group বেশি flagged, (৪) কোন variable-এর মধ্যে correlation, (৫) ৫টা model-এর মধ্যে কোনটা সেরা, (৬) H-এর অবদান কত, (৭) asteroid কি প্রাকৃতিক cluster বানায়।


**প্রশ্ন 5: এই কাজ কি আসলে prediction, নাকি একটা rule নকল করা?**

উত্তর: সৎভাবে বললে rule নকল করার কাছাকাছি। NASA-র flag MOID আর H-এর নির্দিষ্ট ফাংশন। আমরা MOID হিসাব করতে পারি না কারণ orbital angle নেই, তাই model সেই অজানা অংশ অন্য feature থেকে আন্দাজ করে। এজন্যই F1 ০.৫৮-এ আটকে যায়। এর ব্যবহারিক মূল্য হলো ব্যাখ্যা: কেন এই asteroid flagged, আর কোন feature কাজ করে।


### খ. ডেটা ও cleaning


**প্রশ্ন 6: ডেটা কোথা থেকে এসেছে? কীভাবে সংগ্রহ করেছ?**

উত্তর: NASA NeoWs catalog থেকে (NASA/JPL CNEOS)। আমরা একটা resumable importer লিখেছি যেটা একটা একটা করে পাতা নামায় আর প্রতি পাতার পর progress সেভ করে, কারণ পুরো crawl-এ কয়েক ঘণ্টা লাগে। আমরা ৪৩,০০০টা asteroid পেয়েছি।


**প্রশ্ন 7: পুরো ডেটা নাওনি কেন? এতে কি পক্ষপাত আসে?**

উত্তর: NASA-র API আজ ৬৩,৪৩৭টা দেখায়, আমরা প্রায় দুই-তৃতীয়াংশ নিয়েছি। API কোন ক্রমে পাতা দেয় আমরা নিয়ন্ত্রণ করি না, তাই এটা random sample কিনা নিশ্চিত বলতে পারি না। এটা আমাদের সীমাবদ্ধতা হিসেবে রিপোর্টে লেখা আছে।


**প্রশ্ন 8: ডেটা আসল কিনা কীভাবে নিশ্চিত হলে?**

উত্তর: আমরা Apophis-এর একটা row NASA-র live API-র সাথে মিলিয়েছি, সব field হুবহু মিলেছে। এছাড়া সংখ্যাগুলো (যেমন Apophis H = 19.09, eccentricity 0.191) বাস্তবের সাথে সামঞ্জস্যপূর্ণ।


**প্রশ্ন 9: কী কী cleaning করেছ?**

উত্তর: ১৬৮টা row-এ H = 99.99 ছিল, যেটা NASA-র “অজানা”র placeholder, আসল মাপ নয়, তাই বাদ দিয়েছি। ১১টা row-এ H ছিল না, সেগুলোও বাদ। ফলে ৪৩,০০০ থেকে ৪২,৮২১ row। কোনো duplicate ছিল না। ৪১৬টা data_arc_days ফাঁকা ছিল, median দিয়ে ভরেছি, কিন্তু কোনো model এটা ব্যবহার করে না।


**প্রশ্ন 10: Missing value কীভাবে সামলেছ? কেন mean/median দিয়ে সব ভরোনি?**

উত্তর: H নেই মানে asteroid-এর সবচেয়ে গুরুত্বপূর্ণ feature নেই, আর মাত্র ১১টা row, তাই ভরার চেয়ে বাদ দেওয়া নিরাপদ। শুধু data_arc_days (যেটা model-এ যায় না) median দিয়ে ভরেছি।


**প্রশ্ন 11: Semi-major axis-এ log নিয়েছ কেন?**

উত্তর: কিছু asteroid-এর axis ২,৯৪৬ AU পর্যন্ত (comet-এর মতো), সংখ্যায় মাত্র কয়েকটা কিন্তু মান বিশাল। এরা distance-ভিত্তিক model আর linear model-কে নষ্ট করে দিতে পারে। Log সেই প্রভাব কমায়। ৩টা উপায় (raw, log, clipped+log) পরীক্ষা করে log রেখেছি।


**প্রশ্ন 12: Sentry flag আর data_arc_days কেন ব্যবহার করোনি?**

উত্তর: Sentry flag NASA-র একই impact বিশ্লেষণ থেকে আসে, তাই label-এর সাথে জড়িয়ে আছে। data_arc_days বলে কতদিন asteroid পর্যবেক্ষণ হয়েছে, এটা telescope-এর ব্যাপার, orbit-এর না। বড় বা কাছের asteroid বেশিদিন দেখা হয়, তাই এটা label-এর সাথে correlated (০.২৯)। ব্যবহার করলে F1 বাড়ত ঠিকই (trial log-এ আছে), কিন্তু সেটা অন্যায্য সুবিধা। দুটোই trial করে দেখিয়ে ইচ্ছা করে বাদ দিয়েছি।


**প্রশ্ন 13: JPL close-approach টেবিল যোগ করলে কী হয়েছিল?**

উত্তর: আমাদের ডকুমেন্টেশন অনুযায়ী F1 ০.৯৭ হয়েছিল, কিন্তু সেটা leakage: ওই টেবিলে থাকাটাই ইঙ্গিত করে asteroid Earth-এর ০.০৫ AU-এর মধ্যে আসে, যেটা label-এর শর্তের অর্ধেক। তাই বাদ দিয়েছি। (এই পরীক্ষা আমরা এবার নতুন করে চালাইনি, লিখিত নোট থেকে বলছি।)


### গ. EDA


**প্রশ্ন 14: EDA থেকে সবচেয়ে গুরুত্বপূর্ণ কী পেলে?**

উত্তর: Size সবচেয়ে বড় সূত্র: ৯৮.৮% hazardous asteroid-এর H ≤ 22। Orbit group-এর মধ্যে Apollo (৯.৭%) বেশি, Amor (১.২%) কম। Hazardous-দের perihelion ছোট আর eccentricity বেশি।


**প্রশ্ন 15: Spearman correlation কেন, Pearson না?**

উত্তর: ডেটায় অনেক extreme মান আছে (যেমন বিশাল semi-major axis)। Spearman rank-এর ওপর কাজ করে, তাই extreme মানে প্রভাবিত হয় না, আর সরল রেখার সম্পর্ক ধরে নেয় না।


**প্রশ্ন 16: Atira-তে ২১% দেখাচ্ছে, তাহলে Atira-ই সবচেয়ে বিপজ্জনক?**

উত্তর: না। Atira-তে মাত্র ৪২টা asteroid, তার মধ্যে ৯টা hazardous। এত কম সংখ্যায় হার অবিশ্বাস্য। তাই আমরা ওই সংখ্যার ওপর সিদ্ধান্ত নিই না।


**প্রশ্ন 17: Imbalanced ডেটায় accuracy কেন চলে না?**

উত্তর: ৯৩.৬% asteroid hazardous না, তাই model সবসময় “না” বললেই ৯৩.৬% accuracy পায়, অথচ একটা hazardous-ও ধরেনি। তাই F1, precision, recall আর PR-AUC দেখেছি।


### ঘ. Preprocessing ও পদ্ধতি


**প্রশ্ন 18: Train/test split কীভাবে করেছ? stratify কেন?**

উত্তর: ৮০/২০, seed ৪২। Stratify করেছি যাতে train আর test দুই জায়গাতেই hazardous-এর হার একই (৬.৪৪%) থাকে। না করলে test set-এ hazardous কম-বেশি পড়ে যেতে পারত।


**প্রশ্ন 19: Test set কখন ব্যবহার করেছ? Data leakage কীভাবে এড়িয়েছ?**

উত্তর: সব tuning আর preprocessing trial শুধু train set-এর ভেতরে cross-validation দিয়ে। Test set শুধু শেষে স্কোর করতে। Scaler Pipeline-এর ভেতরে, তাই শুধু train ডেটা থেকে শেখে। Label-এর কাছাকাছি column (Sentry, data_arc) বাদ দিয়েছি।


**প্রশ্ন 20: Preprocessing trial-এ কী কী চেষ্টা করেছ?**

উত্তর: ৩৩টা trial, ৫ ধাপে: ছয়টা scaler, orbit size-এর তিনটা রূপ, নতুন feature (forward selection), feature বাদ দেওয়া, আর imbalance সামলানো। প্রতিটা ৩-fold CV-তে ৫টা model দিয়ে মাপা, আর ০.০০৩-এর বেশি উন্নতি না হলে নেওয়া হয়নি। সব trial results/preprocessing/trial_log.csv-তে আছে।


**প্রশ্ন 21: Trial-এর পর Random Forest-এর স্কোর কমল কেন?**

উত্তর: Search-টা পাঁচটা model-এর গড় F1 বাড়ানোর জন্য করা, শুধু forest-এর জন্য না। Linear আর distance model বিশাল লাভ পেয়েছে (+০.১৪৪ আর +০.০৩৯)। Tree model নিজে থেকেই threshold খুঁজে নেয় (এটা আমাদের ব্যাখ্যা), তাই লাভ হয়নি। Random Forest-এর test F1 ০.০২২ কমেছে, কিন্তু cross-validation-এ কমেছে মাত্র ০.০০৫ (০.৫৪৬ থেকে ০.৫৪১)। সেটা আমরা রিপোর্টে খোলাখুলি লিখেছি।


**প্রশ্ন 22: Class imbalance কীভাবে সামলেছ? Oversampling/SMOTE কেন না?**

উত্তর: Class weight (balanced) দিয়ে, KNN ছাড়া (ওর option নেই)। Oversampling trial-এ একটু ভালো ফল দিয়েছিল (+০.০০৭), কিন্তু GridSearchCV-এর ভেতরে row কপি হয়ে train আর validation দুটোতেই চলে যায়, এটা leakage। ঠিকভাবে করতে imbalanced-learn দরকার, তাই নেইনি।


**প্রশ্ন 23: Scaler কেন শুধু Logistic আর KNN-এ?**

উত্তর: এই দুটো model feature-এর মাপের ওপর নির্ভর করে (Logistic-এর ওজন, KNN-এর দূরত্ব)। Tree-ভিত্তিক model শুধু “feature ≤ threshold” তুলনা করে, তাই scaling বদলালে ফল বদলায় না।


**প্রশ্ন 24: Eccentricity বাদ দিলে কেন?**

উত্তর: Stage 4-এ এক এক করে feature বাদ দিয়ে দেখেছি। Eccentricity বাদ দিলে গড় F1 কমেনি আর কোনো model ০.০০৫-এর বেশি খারাপ হয়নি, কারণ তার তথ্য perihelion আর semi-major axis-এই আছে।


### ঙ. Model ও Metric


**প্রশ্ন 25: ৫টা model কেন বেছেছ?**

উত্তর: পাঁচটা ভিন্ন পরিবার: linear (Logistic, base), একক tree, bagging (Random Forest), boosting (Gradient Boosting) আর distance-ভিত্তিক (KNN)। এতে তুলনা অর্থপূর্ণ হয় আর দেখা যায় কোন ধরনের model এই ডেটার জন্য ভালো।


**প্রশ্ন 26: Random Forest কীভাবে কাজ করে? একটা Decision Tree-র চেয়ে ভালো কেন?**

উত্তর: ২০০টা গাছ, প্রতিটা ডেটার আলাদা random নমুনা আর feature-এর আলাদা অংশ দেখে শেখে, তারপর সবাই ভোট দেয়। একটা গাছ ডেটার সামান্য বদলে অনেক বদলে যায় (অস্থির, overfit করে)। গড় করলে ভুলগুলো একে অপরকে কাটাকাটি করে, তাই ফল স্থিতিশীল। আমাদের ফলেও: Tree ROC-AUC ০.৮৪, Forest ০.৯৭।


**প্রশ্ন 27: Boosting আর bagging-এর পার্থক্য কী?**

উত্তর: Bagging-এ গাছ সমান্তরালে স্বাধীনভাবে শেখে, শেষে ভোট। Boosting-এ গাছ একটার পর একটা, প্রতিটা আগেরগুলোর ভুল ঠিক করতে শেখে।


**প্রশ্ন 28: Hyperparameter কীভাবে ঠিক করেছ?**

উত্তর: GridSearchCV, ৫-fold stratified cross-validation, scoring = F1, শুধু train set-এ। যেমন Random Forest-এ depth আর min_samples_leaf, KNN-এ K আর weights। সেরা সংমিশ্রণ বেছে test set-এ একবার স্কোর করেছি।


**প্রশ্ন 29: Precision আর recall বলো। কোনটা বেশি গুরুত্বপূর্ণ?**

উত্তর: Precision: model যেগুলো hazardous বলল তার কত সঠিক। Recall: আসল hazardous-এর কত ধরা পড়ল। Screening-এ recall বেশি দরকারি কারণ মিস করা ক্ষতিকর। কিন্তু precision একদম কম হলে false alarm-এ ব্যবহারযোগ্যতা নষ্ট। F1 দুটোর ভারসাম্য। Random Forest-এ recall ০.৮৫, precision ০.৪৪।


**প্রশ্ন 30: F1 ০.৫৮ কি ভালো?**

উত্তর: এটা সীমিত, কিন্তু bug-এর জন্য নয়। MOID হিসাব করতে orbital angle লাগে যা আমাদের ডেটায় নেই। ROC-AUC ০.৯৭ দেখায় model-এর র‍্যাঙ্কিং খুবই ভালো। Threshold ঠিক করলে F1 একটু বাড়তে পারে।


**প্রশ্ন 31: ROC-AUC আর PR-AUC কেন দুটোই?**

উত্তর: ROC-AUC threshold-নিরপেক্ষ র‍্যাঙ্কিংয়ের মান। কিন্তু imbalanced ডেটায় ROC আশাবাদী দেখায়, তাই PR-AUC-ও দেখেছি, যেটা hazardous class-এর ওপর বেশি মনোযোগী।


**প্রশ্ন 32: Confusion matrix পড়ে বোঝাও।**

উত্তর: Random Forest: ৭,৪২০ not hazardous ঠিক (TN), ৫৯৩ ভুল alarm (FP), ৮২টা hazardous মিস (FN), ৪৭০টা ধরা (TP)। মানে ৫৫২টার মধ্যে ৪৭০টা ধরেছে (recall ০.৮৫), আর যাদের flag করেছে (১,০৬৩টা) তাদের প্রায় ৪৪% সত্যিই hazardous।


**প্রশ্ন 33: Overfitting হয়েছে কিনা কীভাবে বুঝলে?**

উত্তর: Random Forest-এর cross-validated F1 (train-এর ভেতরে) ০.৫৮৬ আর test F1 ০.৫৮২, প্রায় সমান। বড় ফাঁক থাকলে overfitting বলতাম।


**প্রশ্ন 34: Random Forest-এর feature importance কী বলে?**

উত্তর: H ০.৩৮, h_le_22 ০.৩১, radial gap ০.১২, perihelion ০.১২, inclination ০.০৪, log axis ০.০৩। মানে size-সম্পর্কিত দুটো মিলে প্রায় ৭০%।


**প্রশ্ন 35: H আর h_le_22 দুটোই রেখেছ কেন? একটা তো অন্যটার অংশ।**

উত্তর: H থেকেই h_le_22 হিসাব করা। Linear আর KNN model threshold নিজে শিখতে পারে না, তাই h_le_22 তাদের ব্যাপক সাহায্য করেছে (Logistic F1 ০.৪০ থেকে ০.৫৪৫)। Tree-এর জন্য এটা অতিরিক্ত,


**প্রশ্ন 36: H বাদ দিলে কী হয়?**

উত্তর: সব model-এর F1 ~০.৫৪–০.৫৮ থেকে ০.২২–০.২৫-এ নেমে যায়, Random Forest ০.২৪৩। কারণ size NASA-র নিয়মের অর্ধেক, আর আমাদের orbit column দিয়ে বাকি অর্ধেক ভালোভাবে ফেরানো যায় না।


**প্রশ্ন 37: Model-এ H দেওয়াটা কি cheating? Label-এর অংশ তো H।**

উত্তর: H একটা input, label না, তাই এটা leakage না। কিন্তু সত্যি যে task টা একটা জানা rule নকল করার কাছাকাছি, আর এজন্যই size এত গুরুত্বপূর্ণ। এটা আমরা সীমাবদ্ধতায় সরাসরি লিখেছি।


### চ. Clustering


**প্রশ্ন 38: K-Means কেন করেছ? k=3 কীভাবে বাছলে?**

উত্তর: প্রশ্ন ছিল label ছাড়া asteroid কি প্রাকৃতিক দল বানায়। Orbit-এর তিনটা বৈশিষ্ট্য (log axis, eccentricity, inclination) scale করে k=২ থেকে ৮ চালিয়েছি, silhouette সবচেয়ে বেশি k=৩-এ (০.৩৯)। Elbow chart-ও এঁকেছি।


**প্রশ্ন 39: Cluster-গুলো Atira/Aten/Apollo/Amor-এর সাথে মেলে না কেন?**

উত্তর: ওই চারটা group সংজ্ঞায়িত Earth-এর orbit-এর সাপেক্ষে, আর K-Means দেখে orbit-এর নিজের আকার (বিশেষ করে inclination আর size)। দুটো আলাদা জিনিস, তাই Adjusted Rand Index মাত্র ০.০৩। এটা একটা অর্থপূর্ণ ফল: প্রচলিত শ্রেণিবিভাগ orbit-এর প্রাকৃতিক গঠনের সাথে এক না।


**প্রশ্ন 40: Cluster থেকে কী জানলে?**

উত্তর: High-inclination (গড় ৩০°) আর বড় asteroid-এর cluster-এ hazardous ৮.৯%, ছোট কম-inclination cluster-এ ৩.৬%। (Clustering-এর জন্য ১০ AU-এর বেশি axis-এর ক'টা comet-এর মতো orbit বাদ দিয়েছি।)


### ছ. অ্যাপ ও কোড


**প্রশ্ন 41: Library গুলো কোথায় কী কাজে লাগিয়েছ?**

উত্তর: **Tkinter:** পুরো অ্যাপের window। **NumPy:** অ্যাপের statistics (mean, std, median) আর feature-এর হিসাব। **Pandas:** ডেটা load, cleaning, analysis। **Matplotlib:** chart, আর Tkinter-এর ভেতরে বসানো (FigureCanvasTkAgg)। **Seaborn:** EDA আর clustering-এর ছবি। **scikit-learn:** model, scaler, cross-validation, metric।


**প্রশ্ন 42: অ্যাপ model কীভাবে চালায়?**

উত্তর: ml_service.py trained Random Forest (models/hazard_model.joblib) লোড করে। ব্যবহারকারী চারটা সংখ্যা (a, e, i, H) দিলে ml/features.py একই ফর্মুলায় পুরো feature বানায়, model probability দেয় আর model.predict() দিয়ে hazardous/না label ঠিক হয় (ডিফল্ট ০.৫ সীমা)। অ্যাপ NASA-র আসল flag পাশে দেখায় তুলনার জন্য।


**প্রশ্ন 43: Training আর অ্যাপে feature একই হচ্ছে কীভাবে নিশ্চিত করলে?**

উত্তর: Feature বানানোর কোড একটাই ফাইলে (features.py), দুই জায়গা থেকেই import হয়। ফর্মুলা আলাদা হলে model ভুল উত্তর দিত।


**প্রশ্ন 44: Model লোড হতে সময় লাগলে অ্যাপ জমে যায় না?**

উত্তর: Model লোড একটা আলাদা thread-এ হয়, window তখনও চলে আর স্ট্যাটাসে “Loading the trained model...” দেখায়। শেষ হলে Tkinter-এর after() দিয়ে main thread-এ UI আপডেট হয়।


**প্রশ্ন 45: scikit-learn-এর ভার্সন আলাদা হলে কী হয়?**

উত্তর: Model card-এ যে ভার্সনে train হয়েছে লেখা আছে (1.9.1)। ভার্সন না মিললে অ্যাপ নিজেই 07_train_final_model.py চালিয়ে model আবার train করে, কয়েক সেকেন্ডে। আমরা অন্য Python আর scikit-learn (1.10) দিয়ে পুরো pipeline আবার চালিয়েছি, প্রতিটা metric হুবহু মিলেছে।


**প্রশ্ন 46: কোড কীভাবে সাজানো? কোন ফাইলে কী?**

উত্তর: main.py একমাত্র entry point। app/ ফোল্ডারে অ্যাপ (gui, manager, validation, analysis, nasa_api, ml_service, ml_window)। ml/ ফোল্ডারে ML pipeline (00 cleaning/EDA, 00b preprocessing, 01–05 পাঁচটা model, 06 তুলনা, 07 final model, 08 clustering, 09 ছবি জড়ো করা)। data/, models/, figures/, docs/ আলাদা। সব সংখ্যা একটা fixed seed (42) দিয়ে পুনরুৎপাদনযোগ্য।


**প্রশ্ন 47: Input validation আছে কি?**

উত্তর: হ্যাঁ। Hazard Predictor-এ সংখ্যা কিনা, সীমার ভেতরে কিনা (যেমন e ০–০.৯৯৯, H ৫–৩৫) আর orbit Sun-এর ভেতর দিয়ে যায় কিনা পরীক্ষা হয়। Mid-term অংশে validation.py আর SQLite-এর constraint আছে।


**প্রশ্ন 48: অ্যাপের সব asteroid-এর জন্য কেন prediction চলে না?**

উত্তর: অ্যাপের ১৫টা sample record-এর মধ্যে ৮টা আমাদের NASA catalog-এ আছে (ID বা নামের নম্বর দিয়ে মেলানো হয়)। বাকিগুলোর orbit আমাদের কাছে নেই, তখন ব্যবহারকারীকে হাতে চারটা সংখ্যা লিখতে বলা হয়।


### জ. কঠিন প্রশ্ন, নিরাপদ উত্তর


**প্রশ্ন 49: Random Forest-ই সেরা কেন বলছ? KNN-এর সাথে তো প্রায় সমান।**

উত্তর: ঠিক বলেছেন। Bootstrap-এ দেখেছি Forest অন্য তিনটার চেয়ে স্পষ্টভাবে এগিয়ে, কিন্তু KNN-এর সাথে পার্থক্য noise-এর সীমার ভেতরে। আমরা Forest বেছেছি কারণ সবচেয়ে ভালো F1 আর cross-validated F1, ভালো ভারসাম্য, আর scaling লাগে না। অর্থাৎ “সামান্য সেরা”, বিশাল ব্যবধানে না।


**প্রশ্ন 50: তোমাদের model দিয়ে কি আসল asteroid বিপদ বুঝতে পারব?**

উত্তর: না। এটা শিক্ষামূলক টুল। Model NASA-র একটা শ্রেণিবিভাগ নকল করে, impact predict করে না, কোনো asteroid-এর পরের flyby নিয়েও কিছু বলে না। অ্যাপের প্রতিটা স্ক্রিনে এটা লেখা।


**প্রশ্ন 51: Apophis-এ model ৯৬% বলছে, এটা কি model-এর কৃতিত্ব?**

উত্তর: আংশিক। Apophis আমাদের training ডেটায় ছিল, তাই NASA-র সাথে মেলাটা মুখস্থ হওয়ার কারণেও হতে পারে। নতুন asteroid-এ এতটা ভালো নাও হতে পারে। অ্যাপও সেই সতর্কবার্তা দেয়।


**প্রশ্ন 52: পুরো ডেটা নিলে কি ফল বদলাত?**

উত্তর: হতে পারে। আমরা জানি না কোন ক্রমে ৪৩,০০০টা এসেছে, তাই sample পক্ষপাতদুষ্ট হতে পারে। আমরা এটা সীমাবদ্ধতায় লিখেছি, আর ভবিষ্যৎ কাজে crawl শেষ করার কথা রেখেছি।


**প্রশ্ন 53: ফল আরও ভালো করতে কী করতে?**

উত্তর: JPL-এর Small-Body Database থেকে ascending node আর argument of perihelion এনে MOID হিসাব করতাম। Threshold cross-validation দিয়ে ঠিক করতাম, probability calibrate করতাম, আর পুরো catalog নিতাম।


**প্রশ্ন 54: এই কাজের কোন অংশ তুমি নিজে করেছ?**

উত্তর: প্রত্যেকে নিজের করা অংশ স্পষ্ট করে বলবেন (কোন স্ক্রিপ্ট বা কোন অংশ লিখেছেন, কী সমস্যা পেয়েছেন, কীভাবে সমাধান করেছেন)। তবে তিনজনকেই পুরো প্রজেক্টের pipeline, ফলাফল আর সীমাবদ্ধতা বুঝতে হবে, কারণ শিক্ষক যেকোনো সদস্যকে যেকোনো অংশ নিয়ে প্রশ্ন করতে পারেন।


## ১৫. মূল সংখ্যাগুলো এক জায়গায়


| বিষয় | সংখ্যা |
|---|---|
| ডেটা | ৪৩,০০০ raw, ৪২,৮২১ clean, ১৪ → ১৭ column; NASA-র মোট ৬৩,৪৩৭ |
| বাদ দেওয়া | ১৬৮ (H = 99.99) + ১১ (H নেই) = ১৭৯ |
| Hazardous হার | ৬.৪% (২,৭৫৯ / ৪২,৮২১); সবসময় “না” বললে accuracy ৯৩.৬% |
| Split | Train ৩৪,২৫৬ / test ৮,৫৬৫ (৫৫২ hazardous), seed ৪২ |
| Preprocessing | ৩৩ trial, ৫ ধাপ, ৬টা final feature |
| সেরা model | Random Forest: F1 0.582, precision 0.442, recall 0.851, ROC-AUC 0.969, PR-AUC 0.682 |
| Confusion matrix | TN 7420, FP 593, FN 82, TP 470 |
| অন্য model F1 | KNN 0.556, Gradient Boosting 0.550, Logistic 0.545, Decision Tree 0.542 |
| H বাদ দিলে | F1 ০.২২–০.২৫ (Random Forest ০.২৪৩) |
| H ≤ 22 | ৯৮.৮% hazardous-এর (২,৭২৭ / ২,৭৫৯) |
| Orbit group হার | Apollo ৯.৭%, Aten ৬.৩%, Amor ১.২%, Atira ২১.৪% (মাত্র ৪২টা) |
| Clustering | k=3, silhouette 0.39, ARI 0.03, hazardous ৮.৯% বনাম ৩.৬% |
| Logistic-এর উন্নতি | F1 0.401 → 0.545 (+0.144) preprocessing-এর পর |
| অনিশ্চয়তা | প্রতিটা F1-এ প্রায় ±০.০৩ (৫৫২ positive); Forest বনাম KNN পরিষ্কার না |


## ১৬. কোন ফাইলে কী (বিস্তারিত মানচিত্র)


| ফাইল / ফোল্ডার | কাজ |
|---|---|
| main.py | একমাত্র entry point: প্রথমে ML pipeline, তারপর অ্যাপ। Option: --full, --everything, --no-show, --skip-ml |
| ml/common.py | Cleaning, split, scoring, ছবি সেভ (সব model-এর জন্য এক) |
| ml/features.py | Feature-এর ফর্মুলা (training আর অ্যাপ দুটোই ব্যবহার করে) |
| ml/00_data_cleaning_eda.py, 00c_eda_seaborn.py | ডেটা বোঝা, cleaning, Seaborn EDA, processed CSV |
| ml/00b_preprocessing_experiments.py | ৩৩টা trial, preprocessing_config.json লেখে |
| ml/01–05 | Logistic, Decision Tree, Random Forest, Gradient Boosting, KNN |
| ml/06_compare_models.py | তুলনার টেবিল, bar chart, ROC/PR curve, H-ablation |
| ml/07_train_final_model.py | অ্যাপের জন্য Random Forest train ও models/ ফোল্ডারে সেভ |
| ml/08_orbit_clusters.py | K-Means clustering |
| app/gui.py, ml_window.py | মূল অ্যাপ আর ML Insights window (৪টা ট্যাব) |
| app/ml_service.py | Model লোড, predict, catalog lookup, input যাচাই |
| tools/ml_dataset_import.py | NASA catalog crawl (resumable) |
| docs/ | PROJECT_GUIDE, PROBLEM_DEFINITION, DATA_SOURCES, FINDINGS, ইত্যাদি |
| ml/VIVA_NOTES.md | দলের নিজস্ব ভাইভা নোট (ইংরেজিতে) |

