# labels=['Sugarcane','Wheat','Cotton','Sunflower','Soybean','Rice']

from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load the models and LabelEncoder
clf_model = RandomForestClassifier(random_state=42)
reg_model_liters = RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_split=5,
                                         min_samples_leaf=5, min_weight_fraction_leaf=0.01, random_state=0)
reg_model_days = RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_split=5,
                                       min_samples_leaf=5, min_weight_fraction_leaf=0.01, random_state=0)
le = LabelEncoder()

# Load your dataset
your_dataset_path = r"data1.csv"  # Replace with the actual path to your dataset
data = pd.read_csv(your_dataset_path)

# Transform categorical 'crop' column to numerical
data['crop'] = le.fit_transform(data['crop'])

# Fit the models with your dataset
X = data.drop(['pump', 'water_liters', 'time', 'days'], axis=1)
y_pump = data['pump']
y_liters = data['water_liters']
y_days = data['days']
clf_model.fit(X, y_pump)
reg_model_liters.fit(X, y_liters)
reg_model_days.fit(X, y_days)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Get the input features from the form
        crop = request.form.get('crop')
        moisture = float(request.form.get('moisture'))
        temp = float(request.form.get('temp'))

        # Transform categorical features if needed
        crop_encoded = le.transform([crop])[0]

        # Use the classification model to decide whether to turn on or off the pump
        clf_prediction = clf_model.predict([[crop_encoded,moisture, temp]])

        if clf_prediction[0] == 1:
            # If the pump is predicted to be turned on, use regression models to predict values
            liters_prediction = reg_model_liters.predict([[crop_encoded,moisture, temp]])
            days_prediction = reg_model_days.predict([[crop_encoded,moisture, temp]])

            result = {
                'action': 'Turn on the pump',
                'liters': float(liters_prediction[0]),
                'days_to_pour_again': float(days_prediction[0])
            }
        else:
            result = {'action': 'Keep the pump off'}

        return render_template('result.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
