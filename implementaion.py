import cv2
import numpy as np
import tensorflow as tf
import math
import csv
from datetime import datetime

# -------------------------------
# CONFIG
# -------------------------------
MODEL_PATH = r"C:\Users\ASUS\Downloads\dataset\pushup_keypoint_model.h5"
IMG_SIZE = 192
DOWN_ANGLE_THRESHOLD = 140   # elbow angle when pushup is fully down (more realistic)
UP_ANGLE_THRESHOLD = 170    # elbow angle when pushup is fully up (more realistic)
FEEDBACK_PIXEL_THRESHOLD = 30  # for back alignment
LOG_CSV = True               # Save rep log to CSV

# Load model
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    print(f"Error loading model with default method: {e}")
    print("Trying to load model with compile=False...")
    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        # Recompile the model manually
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        print("Model loaded successfully with manual recompilation")
    except Exception as e2:
        print(f"Failed to load model: {e2}")
        print("Please retrain the model or check the model path.")
        exit(1)

# -------------------------------
# HELPER FUNCTIONS
# -------------------------------
def preprocess_image(img):
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_resized = img_resized / 255.0
    return np.expand_dims(img_resized, axis=0)

def predict_keypoints(img):
    h, w = img.shape[:2]
    input_tensor = preprocess_image(img)
    pred = model.predict(input_tensor)[0]  # Shape (34,)
    keypoints = pred.copy()
    keypoints[::2] *= w   # x
    keypoints[1::2] *= h  # y
    return keypoints

def draw_keypoints_and_skeleton(img, keypoints):
    # Draw points
    for i in range(0, len(keypoints), 2):
        x, y = int(keypoints[i]), int(keypoints[i+1])
        cv2.circle(img, (x, y), 4, (0, 0, 255), -1)
        # Add keypoint index for debugging
        cv2.putText(img, str(i//2), (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    
    # Optional skeleton lines (example: shoulders->elbows->wrists)
    connections = [(0,2), (2,4), (6,8), (8,10)]  # left/right arm
    for i,j in connections:
        if i < len(keypoints)//2 and j < len(keypoints)//2:
            pt1 = (int(keypoints[i*2]), int(keypoints[i*2+1]))
            pt2 = (int(keypoints[j*2]), int(keypoints[j*2+1]))
            cv2.line(img, pt1, pt2, (0,255,0), 2)
    
    return img

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-7)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

# -------------------------------
# PUSHUP ANALYZER CLASS
# -------------------------------
class PushupAnalyzer:
    def __init__(self):
        self.state = None
        self.count = 0
        self.logs = []

    def analyze(self, keypoints):
        # Debug: print keypoints shape and first few values
        print(f"Keypoints shape: {len(keypoints)}, First 12 values: {keypoints[:12]}")
        
        # Left arm (using more typical pose keypoint indices)
        # Assuming COCO-style keypoints: 5=left_shoulder, 7=left_elbow, 9=left_wrist
        # or adjust based on your model's keypoint format
        if len(keypoints) >= 34:  # 17 keypoints * 2 coordinates
            left_shoulder = (keypoints[10], keypoints[11])  # keypoint 5
            left_elbow = (keypoints[14], keypoints[15])     # keypoint 7  
            left_wrist = (keypoints[18], keypoints[19])     # keypoint 9
            
            right_shoulder = (keypoints[12], keypoints[13]) # keypoint 6
            right_elbow = (keypoints[16], keypoints[17])    # keypoint 8
            right_wrist = (keypoints[20], keypoints[21])    # keypoint 10
        else:
            # Fallback to original indexing
            left_shoulder = (keypoints[0], keypoints[1])
            left_elbow = (keypoints[2], keypoints[3])
            left_wrist = (keypoints[4], keypoints[5])
            right_shoulder = (keypoints[6], keypoints[7])
            right_elbow = (keypoints[8], keypoints[9])
            right_wrist = (keypoints[10], keypoints[11])
        
        left_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
        right_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
        avg_elbow_angle = (left_angle + right_angle)/2
        symmetry = abs(left_angle - right_angle)
        
        print(f"Left angle: {left_angle:.1f}°, Right angle: {right_angle:.1f}°, Avg: {avg_elbow_angle:.1f}°")
        print(f"Current state: {self.state}, Count: {self.count}")

        # Count pushups using state machine with more realistic thresholds
        if avg_elbow_angle <= DOWN_ANGLE_THRESHOLD and self.state != "down":
            self.state = "down"
            print("State changed to DOWN")
        elif avg_elbow_angle >= UP_ANGLE_THRESHOLD and self.state == "down":
            self.state = "up"
            self.count += 1
            print(f"PUSHUP COUNTED! Total: {self.count}")

        # Form feedback
        feedback = []

        # Simplified feedback - remove the complex hip calculation for now
        # since it might be causing issues with keypoint indexing
        if avg_elbow_angle > 175:
            feedback.append("Try bending your arms more!")
        
        # Elbow fully extended check
        if avg_elbow_angle < UP_ANGLE_THRESHOLD and self.state == "up":
            feedback.append("Extend elbows fully!")

        # Symmetry check
        if symmetry > 15:  # degrees
            feedback.append("Equalize left/right arm movement!")

        # Optional: log to CSV (reduce frequency to avoid huge files)
        if LOG_CSV and len(self.logs) % 10 == 0:  # Log every 10th frame
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.logs.append([timestamp, self.count, avg_elbow_angle, left_angle, right_angle, symmetry, feedback])

        return avg_elbow_angle, feedback

    def save_log(self, csv_path="pushup_log.csv"):
        if LOG_CSV and self.logs:
            with open(csv_path, mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp","Count","AvgElbowAngle","LeftElbow","RightElbow","Symmetry","Feedback"])
                writer.writerows(self.logs)
            print(f"Pushup log saved to {csv_path}")

# -------------------------------
# REAL-TIME VIDEO / WEBCAM
# -------------------------------
def run_pushup_counter(video_source=0, save_frames=False):
    analyzer = PushupAnalyzer()
    cap = cv2.VideoCapture(video_source)
    
    frame_count = 0
    print("Starting pushup counter...")
    print("Press 'q' to quit or Ctrl+C to stop")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            keypoints = predict_keypoints(frame)
            frame = draw_keypoints_and_skeleton(frame, keypoints)
            angle, feedback = analyzer.analyze(keypoints)

            # Overlay info
            cv2.putText(frame, f"Pushups: {analyzer.count}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            cv2.putText(frame, f"Avg Elbow Angle: {int(angle)}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
            for i, msg in enumerate(feedback):
                cv2.putText(frame, msg, (10, 110 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

            # Try to display frame, fallback to saving if display fails
            try:
                cv2.imshow("Pushup Counter", frame)
                key = cv2.waitKey(1)
                if key & 0xFF == ord('q'):
                    break
            except cv2.error as e:
                if "not implemented" in str(e).lower() and not save_frames:
                    print("Display not available, saving frames instead...")
                    save_frames = True
                if save_frames:
                    cv2.imwrite(f"pushup_frame_{frame_count:04d}.jpg", frame)
                    frame_count += 1
                    if frame_count % 30 == 0:  # Print status every 30 frames
                        print(f"Processed {frame_count} frames, Pushups: {analyzer.count}")
                else:
                    raise e
            
            # Save frames if in save mode
            if save_frames:
                if frame_count % 30 == 0:  # Save every 30th frame to reduce storage
                    cv2.imwrite(f"pushup_frame_{frame_count:04d}.jpg", frame)
                frame_count += 1

    except KeyboardInterrupt:
        print("\nStopping pushup counter...")
    
    cap.release()
    try:
        cv2.destroyAllWindows()
    except:
        pass  # Ignore if window destruction fails
        
    print(f"Total pushups counted: {analyzer.count}")
    analyzer.save_log()
    if save_frames:
        print(f"Frames saved as pushup_frame_XXXX.jpg (total: {frame_count})")

# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    # To run with webcam:
    run_pushup_counter(0)

    # Or process a video file:
    # run_pushup_counter(r"C:\path\to\video.mp4")
