from flask import Flask, render_template, request
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from newspaper import Article  # Import for URL content extraction
import re
from PIL import Image
import pytesseract


app = Flask(__name__)

# Load the fine-tuned model and tokenizer
model_path = 'fine_tuned_t5_model'
tokenizer = T5Tokenizer.from_pretrained(model_path)
model = T5ForConditionalGeneration.from_pretrained(model_path)

# Check for GPU availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)


def extract_text_from_image(image_path):
    """Extract text from an uploaded image using pytesseract."""
    try:
        image = Image.open(image_path)
        extracted_text = pytesseract.image_to_string(image)
        return extracted_text
    except Exception as e:
        print(f"Error extracting text from image: {e}")
        return None




def generate_questions(text, max_length=50, num_questions=7):
    num_beams = 10
    num_return_sequences = min(num_questions * 2, num_beams)  # Ensure num_return_sequences <= num_beams
    
    input_text = f"generate questions: {text}"
    inputs = tokenizer.encode(input_text, return_tensors="pt").to(device)
    
    outputs = model.generate(
        inputs,
        max_length=max_length,
        num_beams=num_beams,
        early_stopping=True,
        num_return_sequences=num_return_sequences,
        do_sample=True,
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.5
    )
    
    # Decode the generated questions
    questions = [tokenizer.decode(output, skip_special_tokens=True).strip() for output in outputs]
    
    # Remove empty or whitespace-only questions
    questions = [q for q in questions if q.strip()]  # This removes any empty string or questions with only whitespace
    
    # Further post-process to remove redundant words and filter duplicates
    questions = [remove_redundancy(q) for q in questions]
    
    # Filter similar or repetitive questions
    filtered_questions = filter_similar_questions(questions)

    # If no valid questions remain after filtering, return a message instead of an empty list
    if not filtered_questions:
        return ["No valid questions could be generated from the provided input. Please try again with more detailed content."]
    
    # Limit the output to the number of required questions
    return filtered_questions[:num_questions]

def remove_redundancy(question):
    """Remove repeated words in the generated question."""
    words = question.split()
    seen = set()
    result = []
    for word in words:
        if word not in seen:
            result.append(word)
            seen.add(word)
    return ' '.join(result)

def filter_similar_questions(questions, similarity_threshold=0.6):
    """Filter out questions that are too similar based on cosine similarity."""
    # Remove exact duplicates
    unique_questions = list(set(questions))
    
    if len(unique_questions) <= 1:
        return unique_questions
    
    # Use TF-IDF to vectorize the questions
    vectorizer = TfidfVectorizer().fit_transform(unique_questions)
    vectors = vectorizer.toarray()

    # Compute cosine similarity between questions
    similarity_matrix = cosine_similarity(vectors)
    
    filtered_questions = []
    for i, question in enumerate(unique_questions):
        # Add the question to the filtered list if it is not too similar to any already added question
        if all(similarity_matrix[i][j] < similarity_threshold for j in range(i)):
            filtered_questions.append(question)
    
    return filtered_questions

def extract_content_from_url(url):
    """Extracts content from the URL if it's a valid news/article link."""
    try:
        article = Article(url)
        article.download()
        article.parse()
        return article.text
    except Exception as e:
        print(f"Error extracting content from URL: {e}")
        return None

def is_valid_url(url):
    """Validates if the input is a URL."""
    regex = re.compile(
        r'^(?:http|ftp)s?://'  # http:// or https://
        r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+(?:[A-Z]{2,6}\.?|[A-Z0-9-]{2,}\.?)|'  # domain...
        r'localhost|'  # localhost...
        r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}|'  # ...or ipv4
        r'\[?[A-F0-9]*:[A-F0-9:]+\]?)'  # ...or ipv6
        r'(?::\d+)?'  # optional port
        r'(?:/?|[/?]\S+)$', re.IGNORECASE)
    return re.match(regex, url) is not None

@app.route("/", methods=["GET", "POST"])
def index():
    generated_questions = []
    error_message = ""
    
    if request.method == "POST":
        text_input = request.form.get("text_input", "")
        image = request.files.get("image")

        if image:  # If an image is uploaded
            image_path = f"uploads/{image.filename}"  # Save the uploaded image
            image.save(image_path)
            extracted_text = extract_text_from_image(image_path)  # Extract text from the image
            if extracted_text and len(extracted_text.strip()) >= 50:  # Ensure sufficient content
                generated_questions = generate_questions(extracted_text, num_questions=7)
            else:
                error_message = "Could not extract sufficient valid content from the provided image."
        elif is_valid_url(text_input):
            # Extract content from the URL
            extracted_content = extract_content_from_url(text_input)
            if extracted_content and len(extracted_content.strip()) >= 100:  # Ensure sufficient content
                generated_questions = generate_questions(extracted_content, num_questions=7)
            else:
                error_message = "Could not extract sufficient valid content from the provided URL. Please ensure it's a valid article link with enough text."
        else:
            # Check if input is valid text
            if len(text_input.strip()) >= 50:  # Ensure sufficient content
                generated_questions = generate_questions(text_input, num_questions=7)
            else:
                error_message = "Please enter at least 50 characters of valid text to generate meaningful questions."
    
    return render_template("index.html", questions=generated_questions, error_message=error_message)



if __name__ == "__main__":
    app.run(debug=True)
