"""
Smart Personal Health Risk Prediction System
Model Training - Trains ML models and generates evaluation plots
"""

import pandas as pd
import numpy as np
import os
import json
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, roc_curve, auc)
from sklearn.preprocessing import label_binarize

def train_model():
    """Train and evaluate health risk prediction models."""
    
    # Load dataset
    print("📂 Loading dataset...")
    df = pd.read_csv('data/health_data.csv')
    print(f"   Dataset shape: {df.shape}")
    
    # Features and target
    feature_cols = [
        'age', 'gender', 'bmi', 'smoking', 'alcohol_consumption',
        'physical_activity_hrs', 'sleep_hours', 'diet_quality', 'stress_level',
        'water_intake_liters', 'screen_time_hrs', 'daily_steps',
        'bp_systolic', 'bp_diastolic', 'cholesterol', 'blood_sugar',
        'heart_rate', 'family_history'
    ]
    
    X = df[feature_cols]
    y = df['risk_level']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # --- Train Random Forest ---
    print("\n🌲 Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train_scaled, y_train)
    rf_pred = rf_model.predict(X_test_scaled)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    print(f"   Accuracy: {rf_accuracy:.4f}")
    
    # --- Train Gradient Boosting ---
    print("\n🚀 Training Gradient Boosting...")
    gb_model = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        min_samples_split=5,
        random_state=42
    )
    gb_model.fit(X_train_scaled, y_train)
    gb_pred = gb_model.predict(X_test_scaled)
    gb_accuracy = accuracy_score(y_test, gb_pred)
    print(f"   Accuracy: {gb_accuracy:.4f}")
    
    # Select best model
    if gb_accuracy >= rf_accuracy:
        best_model = gb_model
        best_pred = gb_pred
        best_name = "Gradient Boosting"
        best_accuracy = gb_accuracy
    else:
        best_model = rf_model
        best_pred = rf_pred
        best_name = "Random Forest"
        best_accuracy = rf_accuracy
    
    print(f"\n🏆 Best Model: {best_name} (Accuracy: {best_accuracy:.4f})")
    
    # Cross-validation
    cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    print(f"   Cross-Val Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    
    # Classification Report
    risk_labels = ['Low Risk', 'Moderate Risk', 'High Risk', 'Critical Risk']
    print(f"\n📊 Classification Report ({best_name}):")
    print(classification_report(y_test, best_pred, target_names=risk_labels))
    
    # --- Save Model & Artifacts ---
    os.makedirs('models', exist_ok=True)
    os.makedirs('static/images', exist_ok=True)
    
    joblib.dump(best_model, 'models/health_risk_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    
    # Save feature names and model info
    model_info = {
        'model_name': best_name,
        'accuracy': round(best_accuracy, 4),
        'cv_accuracy': round(cv_scores.mean(), 4),
        'feature_columns': feature_cols,
        'risk_labels': risk_labels
    }
    with open('models/model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print("\n💾 Model saved to models/")
    
    # --- Generate Evaluation Plots ---
    print("\n📈 Generating evaluation plots...")
    
    # Set style
    plt.style.use('dark_background')
    sns.set_palette("viridis")
    
    # 1. Confusion Matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = confusion_matrix(y_test, best_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd', 
                xticklabels=risk_labels, yticklabels=risk_labels, ax=ax)
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(f'Confusion Matrix - {best_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('static/images/confusion_matrix.png', dpi=150, bbox_inches='tight',
                facecolor='#1a1a2e', edgecolor='none')
    plt.close()
    
    # 2. Feature Importance
    fig, ax = plt.subplots(figsize=(10, 7))
    importance = best_model.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': importance
    }).sort_values('importance', ascending=True)
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feature_cols)))
    ax.barh(feature_importance['feature'], feature_importance['importance'], color=colors)
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title('Feature Importance', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('static/images/feature_importance.png', dpi=150, bbox_inches='tight',
                facecolor='#1a1a2e', edgecolor='none')
    plt.close()
    
    # 3. Risk Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    risk_counts = df['risk_level'].value_counts().sort_index()
    colors_pie = ['#00d2ff', '#7b68ee', '#ff6b6b', '#ff0844']
    bars = ax.bar(risk_labels, risk_counts.values, color=colors_pie, edgecolor='white', linewidth=0.5)
    for bar, count in zip(bars, risk_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 20,
                str(count), ha='center', va='bottom', fontweight='bold', fontsize=11)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Risk Level Distribution in Dataset', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('static/images/risk_distribution.png', dpi=150, bbox_inches='tight',
                facecolor='#1a1a2e', edgecolor='none')
    plt.close()
    
    # 4. Model Comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    models = ['Random Forest', 'Gradient Boosting']
    accuracies = [rf_accuracy, gb_accuracy]
    bars = ax.bar(models, accuracies, color=['#00d2ff', '#7b68ee'], edgecolor='white', width=0.5)
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                f'{acc:.2%}', ha='center', va='bottom', fontweight='bold', fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Model Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('static/images/model_comparison.png', dpi=150, bbox_inches='tight',
                facecolor='#1a1a2e', edgecolor='none')
    plt.close()
    
    # 5. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(14, 10))
    corr = df[feature_cols + ['risk_score']].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
                center=0, ax=ax, square=True, linewidths=0.5,
                annot_kws={'size': 8})
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('static/images/correlation_heatmap.png', dpi=150, bbox_inches='tight',
                facecolor='#1a1a2e', edgecolor='none')
    plt.close()
    
    print("✅ All evaluation plots saved to static/images/")
    print(f"\n🎉 Training complete! Model accuracy: {best_accuracy:.2%}")
    
    return best_model, scaler

if __name__ == '__main__':
    train_model()
