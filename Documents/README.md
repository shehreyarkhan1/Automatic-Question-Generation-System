This is a web-based application that generates questions from a given text using a pre-trained T5 model. The system also allows users to record verbal answers to the generated questions, converts speech to text, and provides the option to download the questions and answers as a PDF.

Features
Text Input: Enter any text to generate questions related to that text.
Question Generation: Automatically generates multiple questions based on the input text using the T5 model.
Speech Synthesis: Read aloud each question using a voice synthesis feature.
Speech Recognition: Record and convert verbal answers to text.
PDF Export: Download the generated questions and answers as a PDF file.
Demo

Installation
Prerequisites
Python 3.7+
Google Chrome (preferred browser for speech recognition)
Basic knowledge of Flask, Python, HTML, CSS, and JavaScript
Libraries and Tools
Backend (Python)
Flask

pip install Flask
Hugging Face Transformers

pip install transformers
PyTorch (or TensorFlow, depending on your model)
PyTorch

pip install torch
TensorFlow

pip install tensorflow
Frontend (JavaScript)
jsPDF

<script src="https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js"></script>
Setup
Clone the Repository:

git clone https://github.com/your-username/question-generation-system.git
cd question-generation-system
Install Dependencies:

Install the required Python libraries using pip:

pip install Flask transformers torch
Load the Model:

Make sure your T5 model is fine-tuned and saved. Load the model in the Flask application.

Run the Application:

Start the Flask server:

flask run
The app will be available at http://127.0.0.1:5000/.

Open the Application:

Open Google Chrome and navigate to http://127.0.0.1:5000/.

Usage
Enter Text: Enter the text in the input box to generate questions.

Generate Questions: Click the "Generate Questions" button to see the generated questions.

Speak Question: Click the "Speak" button next to any question to hear it read aloud.

Answer Question: Click the "Answer" button to start recording your verbal answer. Once done, click "Answer Complete" to stop the recording. The answer will appear below the question.

Download as PDF: After answering the questions, click the "Download PDF" button to save the questions and answers as a PDF file.

System Requirements
Operating System: Windows, macOS, or Linux
RAM: At least 8GB (16GB preferred)
Storage: Enough space to store the trained model and project files
Browser: Google Chrome (for full speech recognition functionality)
Limitations
Browser Compatibility: The speech recognition feature is primarily supported in Google Chrome.
Model Limitations: The quality of generated questions depends on the training of the T5 model.
Speech Recognition Accuracy: Background noise may affect the accuracy of the speech-to-text conversion.
Performance: Large input text or complex models may slow down the response time.
Future Enhancements
Improve Speech Recognition: Add support for other browsers and improve accuracy.
Question Customization: Allow users to refine or edit generated questions.
Answer Refinement: Provide an option to edit transcribed answers before saving them.
License
This project is licensed under the MIT License. See the LICENSE file for more details.

Acknowledgments
Hugging Face for providing the T5 model
Flask for the web framework
jsPDF for enabling PDF downloads
Mozilla and Google for Speech Synthesis and Recognition APIs