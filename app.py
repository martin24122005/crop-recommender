from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# 1. Load all three saved components
model = joblib.load('xgb_model.pkl')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')

@app.route('/')
def home():
    return "Crop Recommender API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get the JSON data sent from the frontend/user
        data = request.get_json()
        
        # 2. Extract features in the exact order your Colab script expects
        features = [
            data['N'], 
            data['P'], 
            data['K'], 
            data['temperature'], 
            data['humidity'], 
            data['ph'], 
            data['rainfall']
        ]
        
        # 3. Put it into a Pandas DataFrame with the exact column names (just like Cell 7)
        user_data = pd.DataFrame(
            [features], 
            columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        )
        
        # 4. Scale the data using the saved scaler
        scaled_data = scaler.transform(user_data)
        
        # 5. Predict the crop using the XGBoost model
        pred = model.predict(scaled_data)
        
        # 6. Decode the prediction back to the string crop name
        final_crop = le.inverse_transform(pred)[0]
        
        return jsonify({'recommended_crop': str(final_crop).upper()})
    
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
