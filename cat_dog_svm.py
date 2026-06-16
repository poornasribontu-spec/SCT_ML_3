from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

DATASET_PATH = Path("dataset/PetImages")

images = []
labels = []

for label, animal in enumerate(["Cat", "Dog"]):
    folder = DATASET_PATH / animal

    count = 0

    for image_path in folder.iterdir():
        try:
            image = cv2.imread(str(image_path))
            image = cv2.resize(image, (64, 64))
            image = image.flatten()

            images.append(image)
            labels.append(label)

            count += 1

            if count >= 1000:
                break

        except:
            continue

X = np.array(images)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = SVC(kernel="linear")

print("Training SVM...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy * 100:.2f}%")