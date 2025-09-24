import cv2
import mediapipe as mp
import numpy as np
import time
import csv
from datetime import datetime
import json

# Initialize MediaPipe
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=False, 
                   min_detection_confidence=0.5,
                   min_tracking_confidence=0.5)

class VerticalJumpAnalyzer:
    def __init__(self):
        # Calibration settings
        self.pixel_to_meter = 0.005  # Default calibration
        self.reference_height = None  # Will be set during calibration
        self.is_calibrated = False
        
        # Jump detection variables
        self.initial_hip_y = None
        self.max_displacement = 0
        self.jump_count = 0
        self.current_displacement = 0
        self.jump_threshold = 10  # pixels
        self.landing_threshold = 5  # pixels from initial position
        
        # State tracking
        self.state = "ground"  # "ground", "jumping", "in_air", "landing"
        self.jump_start_time = None
        self.jump_peak_time = None
        self.jump_land_time = None
        
        # Data logging
        self.jump_data = []
        self.frame_data = []
        
        # Smoothing filter
        self.hip_y_history = []
        self.filter_size = 5
        
        # Performance metrics
        self.best_jump = 0
        self.avg_jump = 0
        
    def calibrate_with_height(self, known_height_meters, pixel_height):
        """Calibrate using a known height reference"""
        self.pixel_to_meter = known_height_meters / pixel_height
        self.is_calibrated = True
        print(f"Calibrated: 1 pixel = {self.pixel_to_meter:.6f} meters")
        
    def auto_calibrate(self, landmarks, frame_height):
        """Auto-calibrate using person's approximate height"""
        if landmarks:
            # Calculate person's height in pixels (head to foot)
            head_y = landmarks[mp_pose.PoseLandmark.NOSE].y * frame_height
            left_ankle_y = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].y * frame_height
            right_ankle_y = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE].y * frame_height
            foot_y = max(left_ankle_y, right_ankle_y)  # Lower foot
            
            person_height_pixels = foot_y - head_y
            
            # Assume average person height (adjustable)
            estimated_height_meters = 1.7  # meters
            self.pixel_to_meter = estimated_height_meters / person_height_pixels
            self.is_calibrated = True
            print(f"Auto-calibrated: Person height = {person_height_pixels:.1f}px = {estimated_height_meters}m")
            print(f"Calibration: 1 pixel = {self.pixel_to_meter:.6f} meters")
    
    def smooth_position(self, current_y):
        """Apply smoothing filter to reduce noise"""
        self.hip_y_history.append(current_y)
        if len(self.hip_y_history) > self.filter_size:
            self.hip_y_history.pop(0)
        return np.mean(self.hip_y_history)
    
    def analyze_jump(self, landmarks, frame_height, timestamp):
        """Analyze vertical jump from pose landmarks"""
        if not landmarks:
            return None
            
        # Get hip position (average of left and right hip)
        left_hip_y = landmarks[mp_pose.PoseLandmark.LEFT_HIP].y * frame_height
        right_hip_y = landmarks[mp_pose.PoseLandmark.RIGHT_HIP].y * frame_height
        hip_y = (left_hip_y + right_hip_y) / 2
        
        # Apply smoothing
        smoothed_hip_y = self.smooth_position(hip_y)
        
        # Initialize baseline position
        if self.initial_hip_y is None:
            self.initial_hip_y = smoothed_hip_y
            return None
            
        # Calculate displacement (negative because y increases downward)
        self.current_displacement = self.initial_hip_y - smoothed_hip_y
        
        # Update maximum displacement
        if self.current_displacement > self.max_displacement:
            self.max_displacement = self.current_displacement
            self.jump_peak_time = timestamp
        
        # State machine for jump detection
        self._update_jump_state(self.current_displacement, timestamp)
        
        # Log frame data
        frame_info = {
            'timestamp': timestamp,
            'hip_y': smoothed_hip_y,
            'displacement': self.current_displacement,
            'state': self.state
        }
        self.frame_data.append(frame_info)
        
        return {
            'displacement_pixels': self.current_displacement,
            'displacement_meters': self.current_displacement * self.pixel_to_meter if self.is_calibrated else 0,
            'max_displacement_pixels': self.max_displacement,
            'max_displacement_meters': self.max_displacement * self.pixel_to_meter if self.is_calibrated else 0,
            'jump_count': self.jump_count,
            'state': self.state
        }
    
    def _update_jump_state(self, displacement, timestamp):
        """Update jump state machine"""
        if self.state == "ground":
            if displacement > self.jump_threshold:
                self.state = "jumping"
                self.jump_start_time = timestamp
                print(f"Jump started at {timestamp:.2f}s")
                
        elif self.state == "jumping":
            # Check if we've reached peak (displacement decreasing)
            if len(self.hip_y_history) >= 3:
                recent_displacements = [self.initial_hip_y - y for y in self.hip_y_history[-3:]]
                if recent_displacements[-1] < recent_displacements[-2]:
                    self.state = "in_air"
                    
        elif self.state == "in_air":
            # Check if landing (back near ground level)
            if displacement <= self.landing_threshold:
                self.state = "landing"
                self.jump_land_time = timestamp
                self._record_jump()
                
        elif self.state == "landing":
            # Reset to ground state after landing
            if displacement <= self.landing_threshold:
                self.state = "ground"
                # Reset for next jump
                self.max_displacement = 0
                self.initial_hip_y = None  # Will be recalibrated
    
    def _record_jump(self):
        """Record completed jump data"""
        if self.jump_start_time and self.jump_peak_time and self.jump_land_time:
            jump_info = {
                'jump_number': self.jump_count + 1,
                'start_time': self.jump_start_time,
                'peak_time': self.jump_peak_time,
                'land_time': self.jump_land_time,
                'duration': self.jump_land_time - self.jump_start_time,
                'air_time': self.jump_land_time - self.jump_start_time,
                'height_pixels': self.max_displacement,
                'height_meters': self.max_displacement * self.pixel_to_meter if self.is_calibrated else 0,
                'timestamp': datetime.now().isoformat()
            }
            
            self.jump_data.append(jump_info)
            self.jump_count += 1
            
            # Update performance metrics
            heights = [jump['height_meters'] for jump in self.jump_data if jump['height_meters'] > 0]
            if heights:
                self.best_jump = max(heights)
                self.avg_jump = np.mean(heights)
            
            print(f"Jump {self.jump_count} recorded: {jump_info['height_meters']:.3f}m")
    
    def save_data(self, filename="jump_analysis.json"):
        """Save jump data to file"""
        data = {
            'calibration': {
                'pixel_to_meter': self.pixel_to_meter,
                'is_calibrated': self.is_calibrated
            },
            'summary': {
                'total_jumps': self.jump_count,
                'best_jump_meters': self.best_jump,
                'average_jump_meters': self.avg_jump
            },
            'jumps': self.jump_data,
            'frame_data': self.frame_data[-1000:]  # Save last 1000 frames
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Data saved to {filename}")

def draw_analysis_info(frame, analysis_data, analyzer):
    """Draw analysis information on frame"""
    if not analysis_data:
        return frame
        
    h, w = frame.shape[:2]
    
    # Background for text
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (w-10, 200), (0, 0, 0), -1)
    frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
    
    # Text information
    y_offset = 40
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Current measurements
    if analyzer.is_calibrated:
        cv2.putText(frame, f"Height: {analysis_data['displacement_meters']:.3f}m", 
                   (20, y_offset), font, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Max: {analysis_data['max_displacement_meters']:.3f}m", 
                   (20, y_offset + 30), font, 0.8, (0, 255, 255), 2)
        y_offset += 60
    else:
        cv2.putText(frame, "Press 'c' to calibrate", (20, y_offset), font, 0.7, (0, 0, 255), 2)
        y_offset += 30
    
    # Jump count and state
    cv2.putText(frame, f"Jumps: {analysis_data['jump_count']}", 
               (20, y_offset), font, 0.8, (255, 255, 0), 2)
    cv2.putText(frame, f"State: {analysis_data['state']}", 
               (20, y_offset + 30), font, 0.7, (255, 255, 255), 2)
    
    # Performance metrics
    if analyzer.jump_count > 0 and analyzer.is_calibrated:
        cv2.putText(frame, f"Best: {analyzer.best_jump:.3f}m", 
                   (20, y_offset + 60), font, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"Avg: {analyzer.avg_jump:.3f}m", 
                   (20, y_offset + 85), font, 0.6, (0, 255, 0), 2)
    
    # Instructions
    cv2.putText(frame, "Controls: 'c'=calibrate, 'r'=reset, 's'=save, 'q'=quit", 
               (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return frame

def main():
    cap = cv2.VideoCapture(0)
    analyzer = VerticalJumpAnalyzer()
    
    print("Vertical Jump Analyzer")
    print("Controls:")
    print("  'c' - Auto-calibrate using person height")
    print("  'r' - Reset measurements")
    print("  's' - Save data to file")
    print("  'q' - Quit")
    
    start_time = time.time()
    frame_count = 0
    auto_calibrated = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        current_time = time.time() - start_time
        
        # Convert to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(frame_rgb)
        
        # Auto-calibrate after a few frames if not calibrated
        if not auto_calibrated and frame_count > 30 and result.pose_landmarks:
            analyzer.auto_calibrate(result.pose_landmarks.landmark, frame.shape[0])
            auto_calibrated = True
        
        # Analyze jump
        analysis_data = None
        if result.pose_landmarks:
            analysis_data = analyzer.analyze_jump(result.pose_landmarks.landmark, 
                                                 frame.shape[0], current_time)
            
            # Draw pose landmarks
            mp_drawing.draw_landmarks(
                frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
            )
        
        # Draw analysis information
        if analysis_data:
            frame = draw_analysis_info(frame, analysis_data, analyzer)
        
        # Display frame
        cv2.imshow("Vertical Jump AI - Enhanced", frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            if result.pose_landmarks:
                analyzer.auto_calibrate(result.pose_landmarks.landmark, frame.shape[0])
                auto_calibrated = True
            else:
                print("No person detected for calibration")
        elif key == ord('r'):
            analyzer = VerticalJumpAnalyzer()
            auto_calibrated = False
            print("Measurements reset")
        elif key == ord('s'):
            analyzer.save_data()
    
    # Cleanup and final save
    cap.release()
    cv2.destroyAllWindows()
    
    if analyzer.jump_count > 0:
        analyzer.save_data("final_jump_analysis.json")
        print(f"\nSession Summary:")
        print(f"Total jumps: {analyzer.jump_count}")
        if analyzer.is_calibrated:
            print(f"Best jump: {analyzer.best_jump:.3f}m")
            print(f"Average jump: {analyzer.avg_jump:.3f}m")

if __name__ == "__main__":
    main()
