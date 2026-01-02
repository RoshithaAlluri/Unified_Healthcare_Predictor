from flask import Flask, render_template, request, jsonify, redirect, url_for
from flask_pymongo import PyMongo
from bson.objectid import ObjectId
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from authlib.integrations.flask_client import OAuth
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import json
import os

app = Flask(__name__)
app.secret_key = "healthcare_secret_key"

app.config["MONGO_URI"] = "mongodb://localhost:27017/healthcareDB"
mongo = PyMongo(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

class User(UserMixin):
    def __init__(self, user_data):
        self.id = str(user_data['_id'])
        self.name = user_data.get('name', 'User')
        self.email = user_data.get('email')

@login_manager.user_loader
def load_user(user_id):
    u = mongo.db.users.find_one({"_id": ObjectId(user_id)})
    return User(u) if u else None

try:
    model = joblib.load('models/disease_model.pkl')
    with open('models/features.json', 'r') as f:
        feature_names = json.load(f)
except:
    print("❌ Model not found.")
    feature_names = []

@app.route('/')
@login_required
def home():
    metrics = {"accuracy": 0}
    if os.path.exists('models/metrics.json'):
        with open('models/metrics.json') as f: metrics = json.load(f)
    
    # CRITICAL FIX: Use list() to fix the graph not showing data
    history = list(mongo.db.history.find({'user': current_user.email}).sort('_id', -1).limit(5))
    
    return render_template('index.html', metrics=metrics, history=history)

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    priority_list = ['high_fever', 'mild_fever', 'cough', 'headache', 'fatigue', 'vomiting', 'nausea', 'stomach_pain', 'chest_pain', 'breathlessness', 'skin_rash', 'itching', 'chills', 'dizziness', 'muscle_pain', 'joint_pain', 'acidity', 'indigestion', 'stiff_neck']
    
    readable_symptoms = sorted(
        [{'id': s, 'name': s.replace('_', ' ').title()} for s in feature_names],
        key=lambda x: (0 if x['id'] in priority_list else 1, x['name'])
    )

    if request.method == 'POST':
        data = request.json
        selected_symptoms = data.get('symptoms', [])
        
        if len(selected_symptoms) < 2:
            return jsonify({'error': 'Please select at least 2 symptoms.'})

        input_df = pd.DataFrame(0, index=[0], columns=feature_names)
        for symptom in selected_symptoms:
            if symptom in feature_names:
                input_df[symptom] = 1

        probabilities = model.predict_proba(input_df)[0]
        all_classes = model.classes_
        
        # Clinical Rule Engine
        candidate_map = {all_classes[i].strip(): float(probabilities[i] * 100) for i in range(len(all_classes))}
        
        # 1. MIGRAINE LOGIC
        if 'headache' in selected_symptoms:
            if any(s in selected_symptoms for s in ['nausea', 'vomiting', 'acidity', 'indigestion', 'visual_disturbances']):
                candidate_map['Migraine'] = candidate_map.get('Migraine', 0) + 50.0  
            else:
                candidate_map['Migraine'] = candidate_map.get('Migraine', 0) + 15.0

        # 2. COMMON COLD LOGIC
        if 'cough' in selected_symptoms or 'runny_nose' in selected_symptoms:
             candidate_map['Common Cold'] = candidate_map.get('Common Cold', 0) + 40.0

        # 3. SAFETY FILTERS
        if 'Heart attack' in candidate_map and 'chest_pain' not in selected_symptoms:
            candidate_map['Heart attack'] = 0 

        if 'Paralysis (brain hemorrhage)' in candidate_map:
            if 'weakness_of_one_body_side' not in selected_symptoms and 'altered_sensorium' not in selected_symptoms:
                candidate_map['Paralysis (brain hemorrhage)'] = 0

        # Prepare Results
        final_results = []
        for disease, score in candidate_map.items():
            if score > 15:
                advice = "Consult a General Physician."
                if disease in ['Heart attack', 'Paralysis (brain hemorrhage)']: advice = "CRITICAL: Seek emergency care."
                elif disease in ['Migraine', 'Hypertension']: advice = "Chronic: Manage stress/diet. Consult doctor."
                elif disease in ['Common Cold', 'Allergy', 'GERD']: advice = "Common Illness: Symptomatic treatment."
                elif disease in ['Malaria', 'Dengue', 'Typhoid']: advice = "Infection Risk: Blood tests recommended."

                final_results.append({"disease": disease, "confidence": score, "advice": advice})

        final_results = sorted(final_results, key=lambda x: x['confidence'], reverse=True)
        
        # Normalize Display Scores
        if final_results:
            highest = final_results[0]['confidence']
            for res in final_results:
                normalized = (res['confidence'] / highest) * 98 if highest > 0 else 0
                res['confidence'] = round(normalized, 1)

        top_results = final_results[:3]
        if not top_results:
            top_results.append({"disease": "Unspecified Viral Infection", "confidence": 45.0, "advice": "Generic symptoms. Monitor health."})

        # Save History
        primary = top_results[0]
        mongo.db.history.insert_one({
            "user": current_user.email,
            "disease": primary['disease'],
            "confidence": primary['confidence'],
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "symptoms": ", ".join([s.replace('_', ' ') for s in selected_symptoms]),
            "advice": primary['advice']
        })

        return jsonify({'results': top_results})

    return render_template('predict.html', symptoms=readable_symptoms)

# --- Standard Routes ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = mongo.db.users.find_one({"email": request.form['email']})
        if user and check_password_hash(user['password'], request.form['password']):
            login_user(User(user))
            return redirect(url_for('home'))
        return render_template('login.html', error="Invalid credentials")
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        if mongo.db.users.find_one({"email": request.form['email']}): return render_template('signup.html', error="Email exists")
        hashed = generate_password_hash(request.form['password'])
        mongo.db.users.insert_one({"name": request.form['name'], "email": request.form['email'], "password": hashed})
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/logout')
@login_required
def logout(): logout_user(); return redirect(url_for('login'))

@app.route('/google-login')
def google_login(): return redirect(url_for('login')) 

@app.route('/reminders', methods=['GET', 'POST'])
@login_required
def reminders():
    if request.method == 'POST':
        mongo.db.reminders.insert_one({"user": current_user.email, "medicine": request.form['medicine'], "time": request.form['time']})
        return redirect(url_for('reminders'))
    reminders = mongo.db.reminders.find({"user": current_user.email})
    return render_template('reminders.html', reminders=reminders)

@app.route('/delete/<id>')
@login_required
def delete(id): mongo.db.reminders.delete_one({"_id": ObjectId(id)}); return redirect(url_for('reminders'))
if __name__ == "__main__":
    app.run(debug=True)