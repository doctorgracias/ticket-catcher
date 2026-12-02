# Automatic Categorization of User Support Requests

Курсовая работа: «Разработка программной системы для автоматической категоризации обращений пользователей в службу поддержки».
Система относит англоязычные обращения (`subject` + `body`) к категориям (`queue`).

## Dataset
Файл `data/raw/support_tickets.csv` (в архив не входит, положите его сами). Колонки: `subject`, `body`, `queue`, `language`.
Используются только строки с `language == "en"`. Целевая переменная — `queue`.
Предобработка: объединение subject+body, очистка текста, удаление пропусков и дубликатов, анализ распределения классов,
отбрасывание классов реже 10 примеров, стратифицированное разбиение 70/15/15 (`random_state=42`).
TF-IDF и SVD обучаются только на train (без утечки данных). Дисбаланс классов: `class_weight="balanced"` и взвешенный `CrossEntropyLoss`.

## Algorithms
| Модель | Признаки |
|---|---|
| Logistic Regression | TF-IDF |
| Random Forest | TF-IDF |
| Neural Network (PyTorch, 2 скрытых слоя, ReLU, Dropout) | TF-IDF -> TruncatedSVD (300) -> StandardScaler |

Нейросеть: CrossEntropyLoss, Adam, мини-батчи, Early Stopping по validation loss (тест в обучении не участвует).
Лучшая модель выбирается по macro F1 на валидации; метрики на тесте считаются для итогового сравнения.

## Structure
```
app/streamlit_app.py        веб-приложение
src/data_preprocessing.py   загрузка, очистка, разбиение, TF-IDF, SVD
src/model.py                PyTorch-сеть и функции инференса
src/train.py                обучение нейросети (Early Stopping)
src/baseline_models.py      обучение и сравнение 3 моделей -> reports/model_comparison.csv
src/evaluate.py             оценка на тесте, отчёты и графики
data/raw, data/processed    исходные и обработанные данные, TF-IDF/SVD/LabelEncoder
models/                     обученные модели, метаданные, best_model.json
reports/, reports/figures/  CSV-отчёты и графики
```

## Installation
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run (из корня проекта)
```
python src/data_preprocessing.py
python src/baseline_models.py
python src/evaluate.py
streamlit run app/streamlit_app.py
```
`python src/train.py` обучает только нейросеть отдельно (baseline_models.py уже вызывает обучение сети).

## Results
Таблица `reports/model_comparison.csv`, отчёты `reports/classification_report_*.txt`,
графики в `reports/figures/` (confusion matrix, model_comparison.png, f1_comparison.png, nn_training_curve.png).

## Legacy
Файлы HR-проекта (`models/attrition_model.pth`, `notebooks/01_eda.ipynb`, PDF-отчёт) больше не используются; их можно удалить вручную.
