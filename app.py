import gradio as gr
import pickle
import pandas as pd

# Load saved models
with open('xgb_model.pkl', 'rb') as f:
    xgb = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

def predict_crop(n, p, k, temp, humidity, ph, rainfall):
    if temp > 60 or ph > 14 or ph < 0:
        return "⚠️ Invalid values! Please check your inputs."
    
    user_data = pd.DataFrame([[n, p, k, temp, humidity, ph, rainfall]],
                             columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
    scaled = scaler.transform(user_data)
    pred = xgb.predict(scaled)
    crop = le.inverse_transform(pred)[0]
    return f"🌱 Recommended Crop: {crop.upper()}"

app = gr.Interface(
    fn=predict_crop,
    inputs=[
        gr.Number(label="Nitrogen (0–140)"),
        gr.Number(label="Phosphorous (0–140)"),
        gr.Number(label="Potassium (0–140)"),
        gr.Number(label="Temperature °C (5–50)"),
        gr.Number(label="Humidity % (10–100)"),
        gr.Number(label="pH Level (3.5–9.5)"),
        gr.Number(label="Rainfall mm (10–300)"),
    ],
    outputs=gr.Text(label="Prediction"),
    title="🌾 Crop Recommendation System",
    description="Enter your soil and climate data to get the best crop recommendation."
)

app.launch() 