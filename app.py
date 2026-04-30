"""
Smart Personal Health Risk Prediction System
Flask Web Application - Main Entry Point
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load model and scaler
MODEL_PATH = 'models/health_risk_model.pkl'
SCALER_PATH = 'models/scaler.pkl'
INFO_PATH = 'models/model_info.json'

model = None
scaler = None
model_info = None

def load_model():
    """Load the trained model, scaler, and model info."""
    global model, scaler, model_info
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        with open(INFO_PATH, 'r') as f:
            model_info = json.load(f)
        print("✅ Model loaded successfully!")
    else:
        print("⚠️  No trained model found. Run train_model.py first!")

def get_health_recommendations(risk_level, input_data):
    """Generate personalized health recommendations based on risk and input data."""
    recommendations = []
    
    # BMI recommendations
    bmi = input_data.get('bmi', 22)
    if bmi > 30:
        recommendations.append({
            'icon': '⚖️',
            'title': 'Weight Management',
            'text': f'Your BMI ({bmi}) indicates obesity. Consider a balanced diet with caloric deficit and regular exercise.',
            'priority': 'high'
        })
    elif bmi > 25:
        recommendations.append({
            'icon': '⚖️',
            'title': 'Weight Management',
            'text': f'Your BMI ({bmi}) indicates overweight. Focus on portion control and increasing physical activity.',
            'priority': 'medium'
        })
    
    # Smoking
    smoking = input_data.get('smoking', 0)
    if smoking == 2:
        recommendations.append({
            'icon': '🚭',
            'title': 'Quit Smoking',
            'text': 'Smoking significantly increases your health risk. Consider nicotine replacement therapy or counseling.',
            'priority': 'high'
        })
    elif smoking == 1:
        recommendations.append({
            'icon': '🚭',
            'title': 'Stay Smoke-Free',
            'text': 'Great job quitting! Continue to avoid smoking triggers and maintain your smoke-free lifestyle.',
            'priority': 'low'
        })
    
    # Physical Activity
    activity = input_data.get('physical_activity_hrs', 0)
    if activity < 2.5:
        recommendations.append({
            'icon': '🏃',
            'title': 'Increase Physical Activity',
            'text': f'You exercise only {activity} hrs/week. WHO recommends at least 2.5 hours of moderate exercise per week.',
            'priority': 'high'
        })
    elif activity >= 5:
        recommendations.append({
            'icon': '🏃',
            'title': 'Great Activity Level!',
            'text': f'Excellent! You exercise {activity} hrs/week. Keep up the great work!',
            'priority': 'low'
        })
    
    # Sleep
    sleep = input_data.get('sleep_hours', 7)
    if sleep < 6:
        recommendations.append({
            'icon': '😴',
            'title': 'Improve Sleep',
            'text': f'You sleep only {sleep} hours. Aim for 7-9 hours. Establish a consistent sleep schedule.',
            'priority': 'high'
        })
    elif sleep > 9:
        recommendations.append({
            'icon': '😴',
            'title': 'Optimize Sleep',
            'text': f'Sleeping {sleep} hours may indicate underlying issues. Consult a healthcare provider.',
            'priority': 'medium'
        })
    
    # Stress
    stress = input_data.get('stress_level', 5)
    if stress > 7:
        recommendations.append({
            'icon': '🧘',
            'title': 'Manage Stress',
            'text': f'Your stress level ({stress}/10) is high. Try meditation, deep breathing, or yoga.',
            'priority': 'high'
        })
    
    # Diet Quality
    diet = input_data.get('diet_quality', 5)
    if diet < 5:
        recommendations.append({
            'icon': '🥗',
            'title': 'Improve Diet',
            'text': f'Your diet quality ({diet}/10) needs improvement. Increase fruits, vegetables, and whole grains.',
            'priority': 'high'
        })
    
    # Blood Pressure
    bp_sys = input_data.get('bp_systolic', 120)
    if bp_sys > 140:
        recommendations.append({
            'icon': '❤️',
            'title': 'Monitor Blood Pressure',
            'text': f'Your systolic BP ({bp_sys} mmHg) is elevated. Reduce sodium, manage stress, and consult a doctor.',
            'priority': 'high'
        })
    
    # Cholesterol
    chol = input_data.get('cholesterol', 200)
    if chol > 240:
        recommendations.append({
            'icon': '🩸',
            'title': 'Lower Cholesterol',
            'text': f'Your cholesterol ({chol} mg/dL) is high. Reduce saturated fats and increase fiber intake.',
            'priority': 'high'
        })
    
    # Blood Sugar
    sugar = input_data.get('blood_sugar', 100)
    if sugar > 140:
        recommendations.append({
            'icon': '🍬',
            'title': 'Control Blood Sugar',
            'text': f'Your blood sugar ({sugar} mg/dL) is elevated. Limit refined carbs and monitor regularly.',
            'priority': 'high'
        })
    
    # Water
    water = input_data.get('water_intake_liters', 2)
    if water < 1.5:
        recommendations.append({
            'icon': '💧',
            'title': 'Drink More Water',
            'text': f'You drink only {water}L/day. Aim for at least 2-3 liters per day.',
            'priority': 'medium'
        })
    
    # Screen time
    screen = input_data.get('screen_time_hrs', 7)
    if screen > 8:
        recommendations.append({
            'icon': '📱',
            'title': 'Reduce Screen Time',
            'text': f'Your screen time ({screen} hrs/day) is high. Take breaks every 30 minutes using the 20-20-20 rule.',
            'priority': 'medium'
        })
    
    # Daily steps
    steps = input_data.get('daily_steps', 5000)
    if steps < 5000:
        recommendations.append({
            'icon': '👟',
            'title': 'Walk More',
            'text': f'You walk only {steps} steps/day. Aim for at least 7,000-10,000 steps daily.',
            'priority': 'medium'
        })
    
    # Alcohol
    alcohol = input_data.get('alcohol_consumption', 0)
    if alcohol >= 3:
        recommendations.append({
            'icon': '🍷',
            'title': 'Reduce Alcohol',
            'text': 'Heavy alcohol consumption increases multiple health risks. Consider reducing intake significantly.',
            'priority': 'high'
        })
    
    # Sort by priority
    priority_order = {'high': 0, 'medium': 1, 'low': 2}
    recommendations.sort(key=lambda x: priority_order.get(x['priority'], 1))
    
    return recommendations


@app.route('/')
def index():
    """Home page with prediction form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request."""
    if model is None:
        return render_template('result.html', error="Model not loaded. Please train the model first.")
    
    try:
        # Collect input data
        input_data = {
            'age': int(request.form.get('age', 30)),
            'gender': int(request.form.get('gender', 0)),
            'bmi': float(request.form.get('bmi', 22)),
            'smoking': int(request.form.get('smoking', 0)),
            'alcohol_consumption': int(request.form.get('alcohol_consumption', 0)),
            'physical_activity_hrs': float(request.form.get('physical_activity_hrs', 3)),
            'sleep_hours': float(request.form.get('sleep_hours', 7)),
            'diet_quality': float(request.form.get('diet_quality', 5)),
            'stress_level': float(request.form.get('stress_level', 5)),
            'water_intake_liters': float(request.form.get('water_intake_liters', 2)),
            'screen_time_hrs': float(request.form.get('screen_time_hrs', 7)),
            'daily_steps': int(request.form.get('daily_steps', 6000)),
            'bp_systolic': int(request.form.get('bp_systolic', 120)),
            'bp_diastolic': int(request.form.get('bp_diastolic', 80)),
            'cholesterol': int(request.form.get('cholesterol', 200)),
            'blood_sugar': int(request.form.get('blood_sugar', 100)),
            'heart_rate': int(request.form.get('heart_rate', 72)),
            'family_history': int(request.form.get('family_history', 0)),
        }
        
        # Prepare features for prediction
        feature_order = model_info['feature_columns']
        features = np.array([[input_data[f] for f in feature_order]])
        features_scaled = scaler.transform(features)
        
        # Predict
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        
        risk_labels = ['Low Risk', 'Moderate Risk', 'High Risk', 'Critical Risk']
        risk_colors = ['#00d2ff', '#ffd700', '#ff6b35', '#ff0844']
        
        result = {
            'risk_level': risk_labels[prediction],
            'risk_color': risk_colors[prediction],
            'risk_index': int(prediction),
            'probabilities': {
                risk_labels[i]: round(float(p) * 100, 1) 
                for i, p in enumerate(probabilities)
            },
            'confidence': round(float(max(probabilities)) * 100, 1),
            'input_data': input_data,
            'recommendations': get_health_recommendations(prediction, input_data),
            'model_name': model_info['model_name'],
            'model_accuracy': model_info['accuracy']
        }
        
        return render_template('result.html', result=result)
    
    except Exception as e:
        return render_template('result.html', error=str(e))


@app.route('/dashboard')
def dashboard():
    """Analytics dashboard page."""
    stats = {}
    if os.path.exists('data/health_data.csv'):
        df = pd.read_csv('data/health_data.csv')
        stats = {
            'total_samples': len(df),
            'avg_age': round(df['age'].mean(), 1),
            'avg_bmi': round(df['bmi'].mean(), 1),
            'risk_distribution': df['risk_level'].value_counts().sort_index().to_dict()
        }
    return render_template('dashboard.html', stats=stats, model_info=model_info)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """REST API endpoint for predictions."""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        feature_order = model_info['feature_columns']
        features = np.array([[data.get(f, 0) for f in feature_order]])
        features_scaled = scaler.transform(features)
        
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        risk_labels = ['Low Risk', 'Moderate Risk', 'High Risk', 'Critical Risk']
        
        return jsonify({
            'risk_level': risk_labels[prediction],
            'risk_index': int(prediction),
            'probabilities': {
                risk_labels[i]: round(float(p) * 100, 1) 
                for i, p in enumerate(probabilities)
            },
            'confidence': round(float(max(probabilities)) * 100, 1)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5000)
