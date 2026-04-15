import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import ultralytics
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

ultralytics.checks()

model = YOLO("yolov8s.pt")

results = model("image_1.jpg")
result = results[0]

cv2.imshow("YOLOv8", result.plot())
plt.imshow(result.plot()[:, :, ::-1])

boxes = result.boxes.cpu()
print(boxes)
boxes = result.boxes.xyxy.cpu()
print(boxes)
confidences = result.boxes.conf
print(confidences)
classes = result.boxes.cls
print(classes)
class_names = result.names
print(class_names)

img = result.orig_img
plt.imshow(img[:, :, ::-1])

def draw_bboxes(image, results):
    boxes = results[0].boxes.cpu()
    orig_h, orig_w = results[0].orig_shape
    class_names = results[0].names
    for box in boxes:
        class_idx = box.cls
        confidence = box.conf
        if confidence > 0.7:
            x1, y1, x2, y2 = box.xyxy[0].numpy()
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(image, class_names[class_idx.item()], (int(x1), int(y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return image

annotated_img = draw_bboxes(img.copy(), results)
cv2.imshow("YOLOv8", annotated_img)

model = YOLO("yolov8s.pt")
results = model.train(data="masked.yaml", model="yolov8s.pt", epochs=1, batch=8, project='masks', val=True, verbose=True, workers=0)

results = model("maksssksksss0.JPG")
result = results[0]
cv2.imshow("YOLOv8", result.plot())

video_path = "masktrack.mp4"
cap = cv2.VideoCapture(video_path)
while cap.isOpened():
    success, frame = cap.read()
    if success:
        results = model(frame)
        result = results[0]
        cv2.imshow("YOLOv8", result.plot())
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break
cap.release()
cv2.destroyAllWindows()
