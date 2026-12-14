import cv2
import numpy as np


def classify_ripeness(green_percentage):
    if green_percentage > 66:
        return "Ripe", (0, 255, 0)  # Green
    elif green_percentage > 33:
        return "Semi-Unripe", (0, 255, 255)  # Yellow
    else:
        return "Unripe", (255, 0, 0)  # Blue


def process_video(video_path):
    # Read the video
    cap = cv2.VideoCapture(video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert frame to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Define the range for green grapes (ripe)
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])

        # Define the range for purple grapes (unripe)
        lower_purple = np.array([125, 40, 40])
        upper_purple = np.array([175, 255, 255])

        # Create masks for green and purple regions
        mask_green = cv2.inRange(hsv, lower_green, upper_green)
        mask_purple = cv2.inRange(hsv, lower_purple, upper_purple)

        # Combine masks
        mask_total = mask_green | mask_purple

        # Perform morphological operations to combine nearby contours
        kernel = np.ones((5, 5), np.uint8)
        mask_total = cv2.morphologyEx(mask_total, cv2.MORPH_CLOSE, kernel)

        # Find contours of all grapes
        contours_total, _ = cv2.findContours(mask_total, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours_total:
            # Filter out small contours to reduce noise
            if cv2.contourArea(contour) < 1000:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            grape_roi = frame[y:y + h, x:x + w]

            # Calculate percentage of green and purple pixels inside the bounding box
            grape_hsv = cv2.cvtColor(grape_roi, cv2.COLOR_BGR2HSV)
            green_count = cv2.inRange(grape_hsv, lower_green, upper_green).sum() / 255
            purple_count = cv2.inRange(grape_hsv, lower_purple, upper_purple).sum() / 255
            total_pixels = grape_hsv.shape[0] * grape_hsv.shape[1]

            green_percentage = (green_count / total_pixels) * 100

            # Classify the ripeness
            ripeness, color = classify_ripeness(green_percentage)

            # Draw rectangle around the grape and label with ripeness
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = f'{ripeness}: {green_percentage:.1f}% Green'
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Display the result
        cv2.imshow('Grapes Ripeness Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()


# Pass one or more video files on the command line
import sys
video_paths = sys.argv[1:]

for path in video_paths:
    process_video(path)

cv2.destroyAllWindows()
