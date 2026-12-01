import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

model = joblib.load('bisindo_model_xyz.pkl')

df_fresh = pd.read_csv('bisindo_test_fresh.csv')

X_fresh = df_fresh.drop('label', axis=1)
y_fresh = df_fresh['label']

y_pred = model.predict(X_fresh)

accuracy = accuracy_score(y_fresh, y_pred)
print(f"Akurasi pada data fresh: {accuracy:.2%}")
print()
print(classification_report(y_fresh, y_pred))
print()

all_labels = sorted(set(model.classes_) & set(y_fresh))

cm = confusion_matrix(y_fresh, y_pred, labels=all_labels)
cm_df = pd.DataFrame(cm, index=all_labels, columns=all_labels)
print(cm_df)


# cm = confusion_matrix(y_fresh, y_pred, labels=sorted(y_fresh.unique()))
# cm_df = pd.DataFrame(cm, index=sorted(y_fresh.unique()), columns=sorted(y_fresh.unique()))
# print(cm_df)