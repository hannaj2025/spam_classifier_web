# spam_classifier.py
import joblib

model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

def classify_message(message):
    vec = vectorizer.transform([message])
    prob = model.predict_proba(vec)[0][1]
    label = "Spam" if prob > 0.5 else "Not Spam"
    return label, round(prob * 100, 2)




