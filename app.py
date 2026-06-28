import torch
from torch import nn
from torchvision import transforms
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

IMG_SIZE = 128
MODEL_PATH = "cnn_model.pth"
UNKNOWN_THRESHOLD = 55

app = Flask(__name__, static_folder="frontend")
CORS(app)

device = torch.device("cpu")


class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 14 * 14, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


model = CNN().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])


@app.route("/")
def home():
    return send_from_directory("frontend", "index.html")


@app.route("/<path:filename>")
def frontend_files(filename):
    return send_from_directory("frontend", filename)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"success": False, "error": "No image uploaded"})

        file = request.files["image"]
        image = Image.open(file).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image).item()

        dog_probability = round(output * 100, 2)
        cat_probability = round((1 - output) * 100, 2)

        confidence = max(cat_probability, dog_probability)

        if confidence < UNKNOWN_THRESHOLD:
            prediction = "That's not cat neither dog"
        elif dog_probability > cat_probability:
            prediction = "Dog"
        else:
            prediction = "Cat"

        return jsonify({
            "success": True,
            "prediction": prediction,
            "confidence": confidence,
            "cat_probability": cat_probability,
            "dog_probability": dog_probability
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)