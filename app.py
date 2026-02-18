from flask import Flask, render_template, request
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

# Load dataset
data = pd.read_csv("disease.csv")

X = data[['fever', 'cough', 'headache']]
y = data['disease']

# Train model
model = DecisionTreeClassifier()
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X = data[['fever', 'cough', 'headache', 'fatigue', 
          'sore_throat', 'body_pain', 'vomiting']]
y = data['disease']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Check accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

disease_info = {
    "Flu": "Flu is a viral infection causing fever, cough and body pain.",
    "Cold": "Common cold causes cough and sore throat.",
    "Migraine": "Migraine is a severe headache disorder.",
    "Typhoid": "Typhoid is a bacterial infection with fever and weakness.",
    "Healthy": "You appear to have no major symptoms.",
    "Severe Flu": "Severe flu includes high fever and extreme fatigue.",
    "Infection": "General infection may cause vomiting and throat pain."
}

@app.route('/', methods=['GET', 'POST'])
def home():

    prediction = None
    description = None
    confidence = None

    if request.method == 'POST':

        fever = int(request.form.get('fever', 0))
        cough = int(request.form.get('cough', 0))
        headache = int(request.form.get('headache', 0))
        fatigue = int(request.form.get('fatigue', 0))
        sore_throat = int(request.form.get('sore_throat', 0))
        body_pain = int(request.form.get('body_pain', 0))
        vomiting = int(request.form.get('vomiting', 0))

        input_data = [[fever, cough, headache,
                       fatigue, sore_throat,
                       body_pain, vomiting]]

        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]
        confidence = round(max(probabilities) * 100, 2)

        description = disease_info.get(prediction, "")

    return render_template('index.html',
                           prediction=prediction,
                           description=description,
                           confidence=confidence,
                           accuracy=round(accuracy * 100, 2))


if __name__ == '__main__':
    app.run(debug=True)
