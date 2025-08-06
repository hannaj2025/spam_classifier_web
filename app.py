# app.py
from flask import Flask, render_template, request
from spam_classifier import classify_message

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    confidence = None
    message = ""
    if request.method == 'POST':
        message = request.form['message']
        result, confidence = classify_message(message)
    return render_template('index.html', result=result, confidence=confidence, message=message)

if __name__ == '__main__':
    app.run(debug=True)


