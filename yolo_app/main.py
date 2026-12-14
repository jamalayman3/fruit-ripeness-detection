import sys
import cv2
from ultralytics import YOLO

# Load the trained YOLO model
model = YOLO('model/best.pt')

# Paths to the videos
video_paths = sys.argv[1:]  # pass one or more video files on the command line

for video_path in video_paths:
    print(f"Opening video: {video_path}")

    # Create video capture object
    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Process the frame
        results = model(frame)  # Use the model directly for prediction
        annotated_frame = results[0].plot()  # Plot the annotations on the frame
        cv2.imshow('YOLO Detection', annotated_frame)

        # Exit on pressing 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            break

    # Release the video capture and close windows
    cap.release()
    cv2.destroyAllWindows()
