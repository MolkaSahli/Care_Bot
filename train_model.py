import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Load and prepare data
data = pd.read_csv("first_data.csv").dropna(axis=1)

encoder = LabelEncoder()
x = data.iloc[:, 1:]  # Features
y = encoder.fit_transform(data.iloc[:, 0])  # Target labels

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Train Random Forest model
rf_model = RandomForestClassifier(
        n_estimators=800,
        max_depth=60,
        min_samples_split=16,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1
    )

rf_model.fit(x_train, y_train)

# Save model and encoder
with open("model.pkl", "wb") as model_file:
    pickle.dump(rf_model, model_file)

with open("encoder.pkl", "wb") as encoder_file:
    pickle.dump(encoder, encoder_file)

# Save symptom index dictionary
symptoms = x.columns.values
symptom_index = {value: index for index, value in enumerate(symptoms)}

data_dict = {
    "symptom_index": symptom_index,
    "predictions_classes": encoder.classes_,
}

with open("data_dict.pkl", "wb") as data_dict_file:
    pickle.dump(data_dict, data_dict_file)

print("Model training complete. Saved model, encoder, and symptom dictionary.")
accuracy = rf_model.score(x_test, y_test)
print(f"Accuracy du modèle : {accuracy:.4f}")
