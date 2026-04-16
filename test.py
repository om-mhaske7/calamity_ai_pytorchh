import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import CNN

# Same transform as training
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Load test data
test_data = datasets.ImageFolder(
    "data/Dataset_Images/Test",
    transform=transform
)

test_loader = DataLoader(test_data, batch_size=32, shuffle=False, num_workers=0)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = CNN().to(device)
model.load_state_dict(torch.load("modelsa/model.pth", map_location=device))
model.eval()

# Class names
classes = test_data.classes

# Test the model
correct = 0
total = 0
class_correct = [0] * len(classes)
class_total = [0] * len(classes)
confusion = torch.zeros(len(classes), len(classes), dtype=torch.int32)

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        for i in range(labels.size(0)):
            label = labels[i].item()
            pred = predicted[i].item()
            class_correct[label] += (pred == label)
            class_total[label] += 1
            confusion[label, pred] += 1

print(f"Overall Test Accuracy: {100.0 * correct / total:.2f}%")
for idx, cls_name in enumerate(classes):
    if class_total[idx] > 0:
        print(f"{cls_name} Accuracy: {100.0 * class_correct[idx] / class_total[idx]:.2f}%")

print("\nConfusion matrix (rows=true, cols=predicted):")
print("\t" + "\t".join(classes))
for i, cls_name in enumerate(classes):
    row = "\t".join(str(confusion[i, j].item()) for j in range(len(classes)))
    print(f"{cls_name}\t{row}")