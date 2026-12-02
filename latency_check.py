
from ultralytics import YOLO
import cv2
import time
import glob
import os

# Load trained model
model = YOLO("best.pt")

# Get one test image
image_folder = r"C:\WeldProject\processed\test\images"

images = glob.glob(os.path.join(image_folder, "*.jpg"))

if not images:
    print("No test images found!")
    exit()

image_path = images[0]

print("Testing image:", image_path)

# Warm-up prediction (not included in measurement)
model.predict(image_path, imgsz=640, conf=0.25, verbose=False)

# Measure image inference time
latencies = []

for i in range(5):
    start_time = time.perf_counter()

    results = model.predict(
        source=image_path,
        imgsz=640,
        conf=0.25,
        verbose=False
    )

    end_time = time.perf_counter()

    latency = (end_time - start_time) * 1000
    latencies.append(latency)

# Display results
print("\nIMAGE LATENCY RESULTS")
print("Average latency:", round(sum(latencies) / len(latencies), 2), "ms")
print("Minimum latency:", round(min(latencies), 2), "ms")
print("Maximum latency:", round(max(latencies), 2), "ms")

# Display predicted image
annotated_image = results[0].plot()
cv2.imshow("Weld Image Detection", annotated_image)

cv2.waitKey(0)
cv2.destroyAllWindows()
