import sys
sys.path.insert(0, "src")
from model import load_best_model_name, load_inference_bundle, predict_proba_texts

examples = [
    ("I was charged twice for my subscription, please refund the extra payment", "Billing and Payments"),
    ("The server crashes with an error every time I start the application", "Technical Support"),
    ("I want to return a damaged product and get a replacement", "Returns and Exchanges"),
    ("I forgot my password and cannot log in to my work laptop", "IT Support"),
    ("Is there a discount for ordering a large number of licenses?", "Sales and Pre-Sales"),
    ("I need information about the vacation and leave policy", "Human Resources"),
]

bundle = load_inference_bundle(load_best_model_name())
classes = bundle["label_encoder"].classes_
probs = predict_proba_texts(bundle, [t for t, _ in examples])

print("Model:", bundle["name"])
ok = 0
for (text, expected), p in zip(examples, probs):
    i = p.argmax()
    ok += classes[i] == expected
    print(f"{text[:60]:60} | expected: {expected} | predicted: {classes[i]} | p = {p[i]:.2f}")
print(f"Correct: {ok} of {len(examples)}")