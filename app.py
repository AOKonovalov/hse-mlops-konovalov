import pandas as pd
import plotly.express as px
import streamlit as st


def read_predictions(file):
    data = pd.read_csv(file)
    if "prediction" not in data.columns:
        raise ValueError(f"В файле {file.name} нужна колонка prediction.")

    values = pd.to_numeric(data["prediction"], errors="coerce")
    if values.empty or not (values.abs() < float("inf")).all():
        raise ValueError(f"В файле {file.name} должны быть числовые прогнозы.")

    return values


st.title("Прогнозы цен Airbnb")

baseline_file = st.file_uploader("Базовая выборка", type="csv")
new_file = st.file_uploader("Новая выборка", type="csv")

if baseline_file is None or new_file is None:
    st.stop()

try:
    baseline = read_predictions(baseline_file)
    new = read_predictions(new_file)
except ValueError as error:
    st.error(str(error))
    st.stop()

summary = pd.DataFrame({
    "Базовая": [len(baseline), baseline.mean(), baseline.median()],
    "Новая": [len(new), new.mean(), new.median()],
}, index=["Число объектов", "Средний прогноз", "Медианный прогноз"])

st.table(summary.round(2))

predictions = pd.concat([
    pd.DataFrame({"Прогноз цены": baseline, "Выборка": "Базовая"}),
    pd.DataFrame({"Прогноз цены": new, "Выборка": "Новая"}),
], ignore_index=True)

histogram = px.histogram(
    predictions,
    x="Прогноз цены",
    color="Выборка",
    histnorm="percent",
    barmode="overlay",
    opacity=0.6,
    title="Распределение прогнозов",
)
histogram.update_traces(bingroup="predictions")
histogram.update_yaxes(title="Доля объектов, %")
st.plotly_chart(histogram)

box = px.box(
    predictions,
    x="Выборка",
    y="Прогноз цены",
    color="Выборка",
    title="Медиана и разброс прогнозов",
)
st.plotly_chart(box)