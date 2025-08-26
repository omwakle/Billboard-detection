from ultralytics import YOLO
import cv2
import os

# ✅ Load the trained YOLOv8 model
model = YOLO(r"C:\Billboard_detection\yolov5\runs\detect\train9\weights\best.pt")

# ✅ Open the input video file
video_path = "temp_video.mp4"
cap = cv2.VideoCapture(video_path)

# ✅ Automatically create the output folder if not exists
output_folder = "output_videos"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# ✅ Output video file path
output_path = os.path.join(output_folder, "output_billboards.mp4")

# ✅ Get video properties
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# ✅ Output video writer
out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height))

# ✅ Billboard Class Name (Replace if your class name is different)
BILLBOARD_CLASS_NAME = "billboard"

# ✅ Fast processing without lag
print("[INFO] Processing video... This may take a while.")

frame_count = 0
billboard_count = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # ✅ Run YOLOv8 on the frame (no display)
    results = model(frame, conf=0.3)

    # ✅ Process detections
    for r in results:
        if r.boxes:
            for box in r.boxes:
                confidence = float(box.conf[0].item())
                cls = int(box.cls[0].item())

                # ✅ Filter only the billboard class
                class_name = model.names[cls]
                if class_name.lower() == BILLBOARD_CLASS_NAME.lower():
                    if confidence > 0.65:
                        # ✅ Get bounding box coordinates
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                        # ✅ Draw bounding box (optional)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        label = f"{class_name} {confidence:.2f}"
                        cv2.putText(frame, label, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                        # ✅ Count billboards
                        billboard_count += 1

    # ✅ Write the processed frame to the output video
    out.write(frame)
    frame_count += 1

    # ✅ Log progress every 100 frames
    if frame_count % 100 == 0:
        print(f"[INFO] Processed {frame_count} frames...")

# ✅ Release resources
cap.release()
out.release()

print("🎉 Detection Complete!")
print(f"✅ Output Video Saved at: {output_path}")
print(f"✅ Total Billboards Detected: {billboard_count}")
print("✅ No pop-up was used, video processed at maximum speed.")
