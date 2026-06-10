from flask import Flask, render_template, request
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

app = Flask(__name__)

# Load model and vectoriser
model     = joblib.load('svm_model.pkl')
vectoriser = joblib.load('tfidf_vectoriser.pkl')

stop_words = set(stopwords.words('english'))
stemmer    = PorterStemmer()

def preprocess_text(text):
    text   = text.lower()
    text   = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [stemmer.stem(t) for t in tokens]
    return ' '.join(tokens)

@app.route('/', methods=['GET', 'POST'])
def index():
    result     = None
    user_input = None
    if request.method == 'POST':
        user_input = request.form['text']
        cleaned    = preprocess_text(user_input)
        features   = vectoriser.transform([cleaned])
        prediction = model.predict(features)[0]
        result     = 'Stress Detected' if prediction == 1 else 'No Stress Detected'
    return render_template('index.html', result=result, user_input=user_input)

if __name__ == '__main__':
    app.run(debug=True)