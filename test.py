import pandas as pd

d = pd.read_csv("reports/model_comparison.csv").set_index("model")
fmt = "{:.3f}".format
t = pd.DataFrame({
    "Macro F1": d["f1_macro"].map(fmt),
    "Accuracy": d["accuracy"].map(fmt),
    "Macro Precision / Recall": d["precision_macro"].map(fmt) + " / " + d["recall_macro"].map(fmt),
    "Weighted F1": d["f1_weighted"].map(fmt),
    "Время обучения / инференса, с": d["train_time_sec"].map("{:.1f}".format) + " / " + d["inference_time_sec"].map("{:.3f}".format),
}).T
print(t.to_string())
t.to_csv("reports/table_for_report.csv", encoding="utf-8-sig")