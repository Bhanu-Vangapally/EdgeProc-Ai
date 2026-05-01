import subprocess
import cv2
import numpy as np
from ultralytics import YOLO

rtsp_url = "rtsp://admin:Edgeadmin502@192.168.0.108:554/cam/realmonitor?channel=1&subtype=0"

model = YOLO("yolov8n.pt")

width, height = 640, 480

cmd = [
    "ffmpeg",
    "-rtsp_transport", "tcp",
    "-i", rtsp_url,
    "-vf", f"scale={width}:{height}",
    "-an",
    "-c:v", "rawvideo",
    "-pix_fmt", "bgr24",
    "-f", "rawvideo",
    "-"
]
# Starts FFmpeg as a background process
# stdout=PIPE → we read video frames from it
# stderr=DEVNULL → hides logs
pipe = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

print("Connected... Press 'q' to exit")

while True:
    raw_frame = pipe.stdout.read(width * height * 3)

    if not raw_frame:
        print("No frame received")
        break

    frame = np.frombuffer(raw_frame, np.uint8).reshape((height, width, 3))

    results = model(frame, verbose=False)
    annotated = results[0].plot()

    cv2.imshow("Live YOLO RTSP", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

pipe.terminate()
cv2.destroyAllWindows()