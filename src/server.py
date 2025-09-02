from flask import Flask, request, jsonify
from flask_cors import CORS
from google.cloud import vision

app = Flask(__name__)
CORS(app)

client = vision.ImageAnnotatorClient()

@app.route('/analyze', methods=['POST'])
def analyze_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    image_file = request.files['image']
    content = image_file.read()
    image = vision.Image(content=content)
    response = client.label_detection(image=image)
    labels = response.label_annotations
    clothing_labels = [l.description for l in labels if any(keyword in l.description.lower() for keyword in ['clothing', 'apparel', 'fashion', 'person'])]
    if not clothing_labels:
        clothing_labels = [l.description for l in labels[:5]]
    return jsonify({'labels': clothing_labels})

if __name__ == '__main__':
    app.run(debug=True)
