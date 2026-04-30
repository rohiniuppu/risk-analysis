"""
Smart Personal Health Risk Prediction System
Dataset Generator - Creates synthetic lifestyle health data
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

NUM_SAMPLES = 5000

def generate_dataset():
    """Generate synthetic health and lifestyle dataset."""
    
    # --- Basic Demographics ---
    age = np.random.randint(18, 81, NUM_SAMPLES)
    gender = np.random.choice([0, 1], NUM_SAMPLES)  # 0=Female, 1=Male
    
    # --- Lifestyle Factors ---
    # Smoking: 0=Never, 1=Former, 2=Current
    smoking = np.random.choice([0, 1, 2], NUM_SAMPLES, p=[0.55, 0.20, 0.25])
    
    # Alcohol: 0=None, 1=Light, 2=Moderate, 3=Heavy
    alcohol = np.random.choice([0, 1, 2, 3], NUM_SAMPLES, p=[0.30, 0.35, 0.25, 0.10])
    
    # Physical Activity: hours per week (0-20)
    physical_activity = np.clip(np.random.exponential(4, NUM_SAMPLES), 0, 20).round(1)
    
    # Sleep Hours per night
    sleep_hours = np.clip(np.random.normal(7, 1.5, NUM_SAMPLES), 3, 12).round(1)
    
    # Diet Quality: 1-10 scale
    diet_quality = np.clip(np.random.normal(5.5, 2, NUM_SAMPLES), 1, 10).round(1)
    
    # Stress Level: 1-10 scale
    stress_level = np.clip(np.random.normal(5, 2.5, NUM_SAMPLES), 1, 10).round(1)
    
    # Daily Water Intake (liters)
    water_intake = np.clip(np.random.normal(2.2, 0.8, NUM_SAMPLES), 0.5, 5).round(1)
    
    # Screen Time (hours per day)
    screen_time = np.clip(np.random.normal(7, 3, NUM_SAMPLES), 1, 16).round(1)
    
    # Daily Steps
    daily_steps = np.clip(np.random.normal(6000, 3500, NUM_SAMPLES), 500, 25000).astype(int)
    
    # --- Health Metrics ---
    # BMI (influenced by activity, diet, age)
    base_bmi = 22 + (age - 30) * 0.05
    bmi = base_bmi - physical_activity * 0.3 + (10 - diet_quality) * 0.4 + np.random.normal(0, 2, NUM_SAMPLES)
    bmi = np.clip(bmi, 15, 50).round(1)
    
    # Blood Pressure Systolic (influenced by age, stress, smoking, BMI)
    bp_systolic = (100 + age * 0.5 + stress_level * 2 + smoking * 5 + 
                   (bmi - 22) * 1.5 + np.random.normal(0, 10, NUM_SAMPLES))
    bp_systolic = np.clip(bp_systolic, 85, 220).astype(int)
    
    # Blood Pressure Diastolic
    bp_diastolic = (60 + age * 0.2 + stress_level * 1 + smoking * 3 + 
                    (bmi - 22) * 0.8 + np.random.normal(0, 7, NUM_SAMPLES))
    bp_diastolic = np.clip(bp_diastolic, 55, 140).astype(int)
    
    # Cholesterol (influenced by diet, age, BMI)
    cholesterol = (150 + age * 0.8 + (10 - diet_quality) * 8 + 
                   (bmi - 22) * 3 + alcohol * 5 + np.random.normal(0, 25, NUM_SAMPLES))
    cholesterol = np.clip(cholesterol, 100, 400).astype(int)
    
    # Blood Sugar / Glucose (mg/dL)
    blood_sugar = (80 + (bmi - 22) * 2 + (10 - diet_quality) * 3 + 
                   age * 0.3 + stress_level * 1.5 + np.random.normal(0, 15, NUM_SAMPLES))
    blood_sugar = np.clip(blood_sugar, 65, 350).astype(int)
    
    # Heart Rate (resting)
    heart_rate = (70 - physical_activity * 0.8 + smoking * 3 + 
                  stress_level * 1.2 + np.random.normal(0, 8, NUM_SAMPLES))
    heart_rate = np.clip(heart_rate, 48, 120).astype(int)
    
    # Family History (0=No, 1=Yes)
    family_history = np.random.choice([0, 1], NUM_SAMPLES, p=[0.6, 0.4])
    
    # --- Calculate Risk Score ---
    risk_score = np.zeros(NUM_SAMPLES)
    
    # Age risk
    risk_score += np.where(age > 60, 15, np.where(age > 45, 8, np.where(age > 35, 3, 0)))
    
    # BMI risk
    risk_score += np.where(bmi > 35, 15, np.where(bmi > 30, 10, np.where(bmi > 25, 5, 0)))
    
    # Smoking risk
    risk_score += smoking * 8
    
    # Alcohol risk
    risk_score += np.where(alcohol == 3, 10, np.where(alcohol == 2, 4, 0))
    
    # Physical activity benefit
    risk_score -= np.clip(physical_activity * 1.5, 0, 12)
    
    # Sleep risk (too little or too much)
    risk_score += np.where((sleep_hours < 5) | (sleep_hours > 9), 8, 
                           np.where((sleep_hours < 6) | (sleep_hours > 8.5), 3, 0))
    
    # Diet quality benefit
    risk_score -= (diet_quality - 5) * 2
    
    # Stress risk
    risk_score += np.where(stress_level > 7, 10, np.where(stress_level > 5, 4, 0))
    
    # BP risk
    risk_score += np.where(bp_systolic > 160, 15, np.where(bp_systolic > 140, 10, 
                           np.where(bp_systolic > 130, 5, 0)))
    
    # Cholesterol risk
    risk_score += np.where(cholesterol > 280, 12, np.where(cholesterol > 240, 8, 
                           np.where(cholesterol > 200, 3, 0)))
    
    # Blood sugar risk
    risk_score += np.where(blood_sugar > 200, 15, np.where(blood_sugar > 140, 10, 
                           np.where(blood_sugar > 110, 4, 0)))
    
    # Family history
    risk_score += family_history * 7
    
    # Sedentary lifestyle
    risk_score += np.where(daily_steps < 3000, 6, np.where(daily_steps < 5000, 3, 0))
    
    # Screen time risk
    risk_score += np.where(screen_time > 10, 5, np.where(screen_time > 8, 2, 0))
    
    # Water intake benefit
    risk_score -= np.where(water_intake > 2.5, 3, np.where(water_intake > 2, 1, 0))
    
    # Add some noise
    risk_score += np.random.normal(0, 3, NUM_SAMPLES)
    risk_score = np.clip(risk_score, 0, 100)
    
    # --- Classify Risk Level ---
    # 0=Low, 1=Moderate, 2=High, 3=Critical
    risk_level = np.zeros(NUM_SAMPLES, dtype=int)
    risk_level[risk_score >= 20] = 1
    risk_level[risk_score >= 40] = 2
    risk_level[risk_score >= 60] = 3
    
    # --- Build DataFrame ---
    df = pd.DataFrame({
        'age': age,
        'gender': gender,
        'bmi': bmi,
        'smoking': smoking,
        'alcohol_consumption': alcohol,
        'physical_activity_hrs': physical_activity,
        'sleep_hours': sleep_hours,
        'diet_quality': diet_quality,
        'stress_level': stress_level,
        'water_intake_liters': water_intake,
        'screen_time_hrs': screen_time,
        'daily_steps': daily_steps,
        'bp_systolic': bp_systolic,
        'bp_diastolic': bp_diastolic,
        'cholesterol': cholesterol,
        'blood_sugar': blood_sugar,
        'heart_rate': heart_rate,
        'family_history': family_history,
        'risk_score': risk_score.round(1),
        'risk_level': risk_level
    })
    
    # Save dataset
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/health_data.csv', index=False)
    
    print(f"✅ Dataset generated: {len(df)} samples")
    print(f"\nRisk Level Distribution:")
    labels = {0: 'Low Risk', 1: 'Moderate Risk', 2: 'High Risk', 3: 'Critical Risk'}
    for level, count in df['risk_level'].value_counts().sort_index().items():
        print(f"  {labels[level]}: {count} ({count/len(df)*100:.1f}%)")
    
    print(f"\nDataset shape: {df.shape}")
    print(f"\nSample statistics:")
    print(df.describe().round(2))
    
    return df

if __name__ == '__main__':
    df = generate_dataset()
    print("\n✅ Dataset saved to data/health_data.csv")
