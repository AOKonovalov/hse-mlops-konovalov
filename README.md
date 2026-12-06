# Проект по ML/DLOps

---

В этом задании я обучил Ridge предсказывать цену объявления Airbnb по параметрам жилья. Взял Ridge как простую модель линейной регрессии для прогноза цены за ночь.

Данные читаю через `boto3` из учебного S3 (`s3://mlops26-course-bucket/prepared/listings.csv`). Для теста оставил сентябрь 2026 года, а обучал на предыдущих месяцах. 

MAE на тесте получился 119.27. Если всегда предсказывать медиану цен из обучающей выборки, MAE будет 146.21.

## Структура проекта

- `notebooks/01_training.ipynb` - загрузка данных, обучение и сравнение MAE.
- `notebooks/02_pipeline.ipynb` - сохранение модели, загрузка и проверка прогнозов.
- `airbnb_mlops/` - код обучения и API.
- `docker/` и `compose.yaml` - сборка и запуск контейнеров.
- `predict.json` - пример запроса с параметрами объявления.

## Запуск

Скопируй шаблон секретов проекта и впиши учебные ключи S3 (`KEY_ID` и `ACCESS_KEY`)

```powershell
Copy-Item .env.example .env
```

Запусти Docker Compose.

```powershell
docker compose up --build
```

Сначала `train` читает данные из S3, обучает модель и сохраняет `model.pkl` в общий том `model-data`. Потом `api` уже подгружает модель из этого тома.

## Проверка API

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post `
  -ContentType 'application/json' -InFile .\predict.json
```

В ответ придет прогноз в поле `price`. Запрос можно отправить и через [Swagger](http://127.0.0.1:8000/docs).
