import pickle
import numpy as np
import json
import google.generativeai as genai
from flask import Flask, request, render_template, jsonify

# Initialize Flask app
app = Flask(__name__)

# Configure Google Gemini API
GOOGLE_API_KEY = "AIzaSyDj3vU7WRlRtQTFeaAgXHe5h9jxegCHZ9c"  # Replace with your actual API key
genai.configure(api_key=GOOGLE_API_KEY)

# Load trained model, encoder, and data dictionary
with open("model.pkl", "rb") as model_file:
    rf_model = pickle.load(model_file)

with open("encoder.pkl", "rb") as encoder_file:
    encoder = pickle.load(encoder_file)

with open("data_dict.pkl", "rb") as data_dict_file:
    data_dict = pickle.load(data_dict_file)

def extract_symptoms_with_gemini(user_input):
    available_symptoms = list(data_dict["symptom_index"].keys())

    # Prepare prompt for Gemini
    prompt = f"""
    Extract medical symptoms from the following text. Only return symptoms that match exactly or 
    are synonymous with symptoms in this list: {available_symptoms}.
    
    Return the response as a JSON object with a single key 'symptoms' containing an array of symptoms.
    If no symptoms are found, return an empty array. if the user's intent isn't medical symptoms, return another key 'text' a response to whatever he wants
    
    User message: {user_input}
    """

    # Initialize Gemini model
    model = genai.GenerativeModel('gemini-1.5-flash')

    # Generate response
    response = model.generate_content(prompt)

    try:
        response_text = response.text
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1
        if json_start >= 0 and json_end > json_start:
            json_str = response_text[json_start:json_end]
            result = json.loads(json_str)
            return result
        else:
            return []
    except Exception as e:
        print(f"Error parsing Gemini response: {e}")
        return []


def explain_result_with_gemini(symptoms_list, rf_prediction):
    # Prepare prompt for Gemini
    prompt = f"""
    We got the list of symptoms form the user input this is the list the user have: {symptoms_list}.
    
    and the doctor said this is the desease: {rf_prediction}
    the doctor is always right so return only explanation and don't contradict him
    Return the response as a JSON object with a single key 'explanation' a string which is the explanation from the symptoms to the disease.
    """

    # Initialize Gemini model
    model = genai.GenerativeModel('gemini-1.5-flash')

    # Generate response
    response = model.generate_content(prompt)

    try:
        response_text = response.text
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1
        if json_start >= 0 and json_end > json_start:
            json_str = response_text[json_start:json_end]
            result = json.loads(json_str)
            return result.get('explanation')
        else:
            return ""
    except Exception as e:
        print(f"Error parsing Gemini response: {e}")
        return ""


def predictDisease(symptoms_list):
    """
    Predict disease based on a list of symptoms
    """
    input_data = [0] * len(data_dict["symptom_index"])
    for symptom in symptoms_list:
        symptom = symptom.strip()
        if symptom in data_dict["symptom_index"]:
            index = data_dict["symptom_index"][symptom]
            input_data[index] = 1

    input_data = np.array(input_data).reshape(1, -1)
    
    rf_prediction = data_dict["predictions_classes"][rf_model.predict(input_data)[0]]
    return rf_prediction

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        user_input = request.form['user_input']
        result = extract_symptoms_with_gemini(user_input)
        extracted_symptoms = []
        text = ""
        if 'symptoms' in result:
            extracted_symptoms =  result['symptoms']
        elif 'text' in result:
            text = result['text']

        if not extracted_symptoms and text == "":
            return jsonify({
                'status': 'error',
                'message': 'No recognized symptoms were found in your description.'
            })
        
        if text != "":
            return jsonify({
            'status': 'success',
            'text': text
        })

        prediction = predictDisease(extracted_symptoms)

        explanation = explain_result_with_gemini(extracted_symptoms, prediction)

        return jsonify({
            'status': 'success',
            'symptoms_detected': extracted_symptoms,
            'prediction': prediction,
            'explanation': explanation
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        })

if __name__ == '__main__':
    app.run(debug=False)
