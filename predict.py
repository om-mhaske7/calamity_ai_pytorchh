import argparse
import os
import torch
from PIL import Image
from torchvision import transforms

from model import CNN   # same as train.py

# class names (VERY IMPORTANT: same order as training folders)
classes = ["Earthquake", "Fire", "Flood", "Normal"]

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description="Predict calamity image class")
parser.add_argument(
    "--image",
    default="data/Dataset_Images/Test/image.png",
    help="Path to the image to predict",
)
parser.add_argument(
    "--model",
    default="models/model.pth",
    help="Path to the saved model state dict",
)
args = parser.parse_args()

# load model
model = CNN().to(device)
model.load_state_dict(torch.load(args.model, map_location=device))
model.eval()

# image preprocessing (SAME as train)
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
])

# load image
image_path = args.image
print("Image path loading:", image_path)
if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image not found: {image_path}")
img = Image.open(image_path).convert("RGB")
print("Image loaded successfully")
img = transform(img).unsqueeze(0).to(device)

# prediction
with torch.no_grad():
    outputs = model(img)
    probabilities = torch.softmax(outputs, dim=1).squeeze(0)
    _, predicted = torch.max(outputs, 1)

# output
predicted_class = classes[predicted.item()]
print(f"🔥 Prediction: {predicted_class}")
print("Class probabilities:")
for i, prob in enumerate(probabilities):
    print(f"{classes[i]}: {prob:.2f}")