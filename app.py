import gradio as gr
import pickle
import numpy as np
from datetime import datetime
import json
import os

# Load trained model
model = pickle.load(open("disease_model.pkl", "rb"))

# Medical history storage
MEDICAL_HISTORY_FILE = "medical_history.json"

def load_medical_history():
    if os.path.exists(MEDICAL_HISTORY_FILE):
        with open(MEDICAL_HISTORY_FILE, 'r') as f:
            return json.load(f)
    return []

def save_medical_history(entry):
    history = load_medical_history()
    history.append(entry)
    with open(MEDICAL_HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)
    return history

def get_medical_history_display():
    history = load_medical_history()
    if not history:
        return "No medical history available."
    
    display = "📋 MEDICAL HISTORY\n" + "="*50 + "\n\n"
    for i, entry in enumerate(history[-5:], 1):  # Show last 5 entries
        display += f"🔹 Entry {i}: {entry['date']}\n"
        display += f"   Disease: {entry['disease']}\n"
        display += f"   Age: {entry['age']} | BP: {entry['bp']} | Sugar: {entry['sugar']}\n"
        display += f"   Risk: {entry['risk_level']}\n\n"
    
    return display

# Disease information
medical_info = {
    "Flu": {
        "precaution": "Drink warm fluids and take rest",
        "doctor": "General Physician",
        "severity": "Medium"
    },
    "COVID-19": {
        "precaution": "Take COVID test and isolate",
        "doctor": "Pulmonologist",
        "severity": "High"
    },
    "Migraine": {
        "precaution": "Avoid stress and bright lights",
        "doctor": "Neurologist",
        "severity": "Low"
    },
    "Dengue": {
        "precaution": "Drink fluids and monitor platelets",
        "doctor": "General Physician",
        "severity": "High"
    },
    "Cold": {
        "precaution": "Take steam and rest",
        "doctor": "ENT Specialist",
        "severity": "Low"
    },
    "Malaria": {
        "precaution": "Take malaria blood test",
        "doctor": "General Physician",
        "severity": "High"
    },
    "Food Poisoning": {
        "precaution": "Drink ORS and avoid outside food",
        "doctor": "Gastroenterologist",
        "severity": "Medium"
    },
    "Pneumonia": {
        "precaution": "Consult doctor immediately",
        "doctor": "Pulmonologist",
        "severity": "High"
    },
    "Allergy": {
        "precaution": "Avoid allergens and dust",
        "doctor": "Dermatologist",
        "severity": "Low"
    },
    "Typhoid": {
        "precaution": "Eat hygienic food and take rest",
        "doctor": "General Physician",
        "severity": "High"
    },
    "Stress": {
        "precaution": "Meditation and proper sleep",
        "doctor": "Psychologist",
        "severity": "Medium"
    },
    "Viral Infection": {
        "precaution": "Hydration and rest",
        "doctor": "General Physician",
        "severity": "Medium"
    },
    "Heart Disease": {
        "precaution": "Seek immediate medical attention",
        "doctor": "Cardiologist",
        "severity": "Critical"
    },
    "Bronchitis": {
        "precaution": "Avoid smoke and take medications",
        "doctor": "Pulmonologist",
        "severity": "Medium"
    },
    "Anxiety": {
        "precaution": "Relaxation and therapy",
        "doctor": "Psychologist",
        "severity": "Low"
    }
}

# Risk assessment function
def assess_risk(age, blood_pressure, sugar_level, predicted_disease):
    risk_factors = []
    risk_level = "Low"
    
    # Age-based risk
    if age > 65:
        risk_factors.append("Age over 65")
        risk_level = "Medium"
    elif age > 45:
        risk_factors.append("Age over 45")
    
    # Blood pressure risk
    if blood_pressure > 140:
        risk_factors.append("High blood pressure")
        risk_level = "High"
    elif blood_pressure > 130:
        risk_factors.append("Elevated blood pressure")
        if risk_level == "Low":
            risk_level = "Medium"
    
    # Sugar level risk
    if sugar_level > 126:
        risk_factors.append("High blood sugar (diabetes range)")
        if risk_level != "High":
            risk_level = "Medium"
    elif sugar_level > 100:
        risk_factors.append("Elevated blood sugar")
    
    # Disease-specific risk
    high_risk_diseases = ["Heart Disease", "COVID-19", "Pneumonia", "Dengue", "Malaria", "Typhoid"]
    if predicted_disease in high_risk_diseases:
        risk_level = "High"
        risk_factors.append(f"High-risk disease: {predicted_disease}")
    
    return risk_level, risk_factors

# Emergency detection function
def detect_emergency(symptoms, age, blood_pressure, sugar_level, predicted_disease):
    emergency_conditions = []
    
    # Critical symptoms
    if symptoms[7]:  # chest_pain
        emergency_conditions.append("Chest pain")
    if symptoms[6]:  # breathing_issue
        emergency_conditions.append("Breathing difficulty")
    if symptoms[9]:  # dizziness
        emergency_conditions.append("Dizziness")
    
    # Critical vital signs
    if blood_pressure > 180 or blood_pressure < 90:
        emergency_conditions.append("Critical blood pressure")
    if sugar_level > 250 or sugar_level < 70:
        emergency_conditions.append("Critical blood sugar")
    
    # Age and disease combination
    if age > 70 and predicted_disease in ["Heart Disease", "Pneumonia", "COVID-19"]:
        emergency_conditions.append(f"High-risk patient with {predicted_disease}")
    
    return emergency_conditions

# Disease prediction function
def predict_disease(
    fever,
    cough,
    headache,
    fatigue,
    body_pain,
    vomiting,
    breathing_issue,
    chest_pain,
    sore_throat,
    dizziness,
    age,
    blood_pressure,
    sugar_level,
    fever_severity,
    pain_severity,
    fatigue_severity
):

    # Use only the original 10 features for model prediction
    model_symptoms = np.array([[
        fever,
        cough,
        headache,
        fatigue,
        body_pain,
        vomiting,
        breathing_issue,
        chest_pain,
        sore_throat,
        dizziness
    ]])

    prediction = model.predict(model_symptoms)[0]

    confidence = np.max(model.predict_proba(model_symptoms)) * 100

    info = medical_info[prediction]

    # Assess risk and detect emergencies
    risk_level, risk_factors = assess_risk(age, blood_pressure, sugar_level, prediction)
    emergency_conditions = detect_emergency(
        [fever, cough, headache, fatigue, body_pain, vomiting, breathing_issue, chest_pain, sore_throat, dizziness],
        age, blood_pressure, sugar_level, prediction
    )
    
    # Generate emergency warning
    emergency_warning = ""
    if emergency_conditions:
        emergency_warning = "🚨 EMERGENCY ALERT 🚨\n"
        emergency_warning += "⚠️ IMMEDIATE MEDICAL ATTENTION REQUIRED\n"
        emergency_warning += "Critical indicators detected:\n"
        for condition in emergency_conditions:
            emergency_warning += f"• {condition}\n"
        emergency_warning += "\n📞 Call emergency services or visit nearest hospital immediately!\n\n"
    
    # Risk assessment section
    risk_section = f"\n🎯 RISK ASSESSMENT:\nRisk Level: {risk_level}\n"
    if risk_factors:
        risk_section += "Risk Factors:\n"
        for factor in risk_factors:
            risk_section += f"• {factor}\n"
    
    # Vital signs summary
    vital_signs = f"\n📋 VITAL SIGNS:\n"
    vital_signs += f"Age: {age} years\n"
    vital_signs += f"Blood Pressure: {blood_pressure} mmHg\n"
    vital_signs += f"Blood Sugar: {sugar_level} mg/dL\n"
    
    # BP status
    if blood_pressure > 140:
        vital_signs += "BP Status: HIGH\n"
    elif blood_pressure > 120:
        vital_signs += "BP Status: Elevated\n"
    else:
        vital_signs += "BP Status: Normal\n"
    
    # Sugar status
    if sugar_level > 126:
        vital_signs += "Sugar Status: HIGH (Diabetes Range)\n"
    elif sugar_level > 100:
        vital_signs += "Sugar Status: Elevated\n"
    else:
        vital_signs += "Sugar Status: Normal\n"

    # Save to medical history
    history_entry = {
        "date": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "disease": prediction,
        "age": age,
        "bp": blood_pressure,
        "sugar": sugar_level,
        "risk_level": risk_level,
        "symptoms": [fever, cough, headache, fatigue, body_pain, vomiting, breathing_issue, chest_pain, sore_throat, dizziness]
    }
    save_medical_history(history_entry)

    result = f"""
{emergency_warning}🩺 AI MEDICAL REPORT

📅 Generated:
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

👤 PATIENT INFORMATION:
{vital_signs}
{risk_section}
🔍 Predicted Disease:
{prediction}

📊 Confidence Score:
{confidence:.2f}%

⚠️ Severity:
{info['severity']}

💊 Precaution:
{info['precaution']}

👨‍⚕️ Recommended Doctor:
{info['doctor']}

{emergency_warning}

⚡ Disclaimer:
This AI assistant is for educational purposes only.
Please consult a certified doctor.
"""

    return result

# AI chatbot
def medical_chatbot(message, history):

    msg = message.lower()

    if "fever" in msg:
        return "Fever may indicate infection. Stay hydrated and monitor temperature."

    elif "covid" in msg:
        return "COVID symptoms include cough, fever, and breathing issues."

    elif "headache" in msg:
        return "Headaches may occur due to stress, dehydration, or migraine."

    elif "cold" in msg:
        return "Rest, steam inhalation, and hydration can help."

    elif "chest pain" in msg:
        return "Chest pain should never be ignored. Consult a doctor immediately."

    else:
        return "Please consult a healthcare professional for accurate medical advice."

# BMI calculator
def bmi_calculator(weight, height):

    height_m = height / 100

    bmi = weight / (height_m ** 2)

    if bmi < 18.5:
        status = "Underweight"
    elif bmi < 25:
        status = "Normal"
    elif bmi < 30:
        status = "Overweight"
    else:
        status = "Obese"

    return f"BMI: {bmi:.2f} ({status})"

# UI
with gr.Blocks(theme=gr.themes.Soft(), title="🏥 AI Medical Assistant") as demo:

    gr.Markdown(
        """
# 🏥 Advanced AI Medical Assistant

### 🩺 Intelligent Healthcare Symptom Analysis System
#### 🤖 Powered by Machine Learning | 📊 Real-time Risk Assessment | 🚨 Emergency Detection

---
**⚠️ Medical Disclaimer:** This AI assistant is for educational purposes only and should not replace professional medical consultation.
Always seek proper medical care for health concerns.
"""
    )

    with gr.Tab("🩺 Disease Prediction"):

        with gr.Row():

            with gr.Column():
                fever = gr.Checkbox(label="Fever")
                cough = gr.Checkbox(label="Cough")
                headache = gr.Checkbox(label="Headache")
                fatigue = gr.Checkbox(label="Fatigue")
                body_pain = gr.Checkbox(label="Body Pain")
                
            with gr.Column():
                vomiting = gr.Checkbox(label="Vomiting")
                breathing_issue = gr.Checkbox(label="Breathing Issue")
                chest_pain = gr.Checkbox(label="Chest Pain")
                sore_throat = gr.Checkbox(label="Sore Throat")
                dizziness = gr.Checkbox(label="Dizziness")
                
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📋 Patient Information")
                age = gr.Number(label="Age", minimum=0, maximum=120, value=25)
                blood_pressure = gr.Number(label="Blood Pressure (systolic mmHg)", minimum=60, maximum=200, value=120)
                sugar_level = gr.Number(label="Blood Sugar Level (mg/dL)", minimum=50, maximum=400, value=100)
                
            with gr.Column():
                gr.Markdown("### 🎯 Symptom Severity (1-10)")
                fever_severity = gr.Slider(minimum=1, maximum=10, value=5, label="Fever Severity")
                pain_severity = gr.Slider(minimum=1, maximum=10, value=5, label="Pain Severity")
                fatigue_severity = gr.Slider(minimum=1, maximum=10, value=5, label="Fatigue Severity")

        output = gr.Textbox(
            label="AI Medical Report",
            lines=20
        )

        predict_btn = gr.Button("🔍 Analyze Symptoms")

        predict_btn.click(
            fn=predict_disease,
            inputs=[
                fever,
                cough,
                headache,
                fatigue,
                body_pain,
                vomiting,
                breathing_issue,
                chest_pain,
                sore_throat,
                dizziness,
                age,
                blood_pressure,
                sugar_level,
                fever_severity,
                pain_severity,
                fatigue_severity
            ],
            outputs=output
        )

    with gr.Tab("📋 Medical History"):
        gr.Markdown("### 📊 Your Medical Records")
        history_display = gr.Textbox(
            label="Previous Consultations",
            value=get_medical_history_display(),
            lines=15,
            interactive=False
        )
        refresh_btn = gr.Button("🔄 Refresh History")
        refresh_btn.click(
            fn=get_medical_history_display,
            outputs=history_display
        )

    with gr.Tab("🤖 AI Medical Chatbot"):

        gr.ChatInterface(
            fn=medical_chatbot,
            title="Medical AI Chatbot"
        )

    with gr.Tab("📊 BMI Calculator"):

        weight = gr.Number(label="Weight (kg)")
        height = gr.Number(label="Height (cm)")

        bmi_output = gr.Textbox(label="BMI Result")

        bmi_btn = gr.Button("Calculate BMI")

        bmi_btn.click(
            fn=bmi_calculator,
            inputs=[weight, height],
            outputs=bmi_output
        )

    gr.Markdown(
        """
---
⚠️ This project is for educational purposes only.
"""
    )

demo.launch()