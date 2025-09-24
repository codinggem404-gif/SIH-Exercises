import cv2
import mediapipe as mp
import numpy as np
import time
import csv
import os

# -------------------------------
# CONFIG
# -------------------------------
VIDEO_SOURCE = 0  # Webcam
SAVE_LOGS = True
LOG_DIR = "fitness_logs"
os.makedirs(LOG_DIR, exist_ok=True)

# Mediapipe Pose
import mediapipe as mp
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# -------------------------------
# UTILITY FUNCTIONS
# -------------------------------
def calculate_angle(a, b, c):
    """Calculate angle between 3 points"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc)+1e-7)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

def get_landmark_coords(lm, frame, landmark):
    """Return pixel coordinates of landmark"""
    return (lm[landmark].x*frame.shape[1], lm[landmark].y*frame.shape[0])

# -------------------------------
# EXERCISE TRACKERS
# -------------------------------
class PushupTracker:
    def __init__(self):
        self.state = None
        self.count = 0

    def update(self, lm, frame):
        try:
            left_shoulder = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_SHOULDER)
            left_elbow = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_ELBOW)
            left_wrist = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_WRIST)

            elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)

            # Improved pushup detection logic with better thresholds
            if elbow_angle <= 140 and self.state != "down":
                self.state = "down"
            elif elbow_angle >= 170 and self.state == "down":
                self.state = "up"
                self.count += 1

            return self.count, elbow_angle
        except Exception as e:
            print(f"Error in pushup tracking: {e}")
            return self.count, 0

class SquatTracker:
    def __init__(self):
        self.state = None
        self.count = 0

    def update(self, lm, frame):
        try:
            left_hip = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_HIP)
            left_knee = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_KNEE)
            left_ankle = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_ANKLE)

            knee_angle = calculate_angle(left_hip, left_knee, left_ankle)

            # Improved squat detection with better thresholds
            if knee_angle <= 120 and self.state != "down":
                self.state = "down"
            elif knee_angle >= 170 and self.state == "down":
                self.state = "up"
                self.count += 1

            return self.count, knee_angle
        except Exception as e:
            print(f"Error in squat tracking: {e}")
            return self.count, 0

class VerticalJumpTracker:
    def __init__(self):
        self.initial_hip_y = None
        self.max_displacement = 0
        self.jump_count = 0
        self.state = "ground"
        self.threshold = 30  # pixels

    def update(self, lm, frame):
        try:
            hip_y = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_HIP)[1]
            
            if self.initial_hip_y is None:
                self.initial_hip_y = hip_y
                return self.jump_count, self.max_displacement
            
            displacement = self.initial_hip_y - hip_y
            
            # State machine for jump detection
            if displacement > self.threshold and self.state == "ground":
                self.state = "jumping"
            elif displacement < -10 and self.state == "jumping":
                self.state = "ground"
                self.jump_count += 1
                
            if displacement > self.max_displacement:
                self.max_displacement = displacement
                
            return self.jump_count, self.max_displacement
        except Exception as e:
            print(f"Error in jump tracking: {e}")
            return 0, 0

# Additional trackers can be implemented:
# - BroadJumpTracker
# - SitUpTracker
# - MedicineBallThrowTracker
# - SprintTracker
# - ShuttleRunTracker
# - EnduranceRunTracker

# -------------------------------
# MAIN LOOP
# -------------------------------
cap = cv2.VideoCapture(VIDEO_SOURCE)

# Initialize trackers
pushup_tracker = PushupTracker()
squat_tracker = SquatTracker()
vertical_jump_tracker = VerticalJumpTracker()

            with open(backup_file, 'w') as f:
                json.dump(session_summary, f, indent=2, default=str)
            
            logger.info(f"Session backup saved: {backup_file}")
            
        except Exception as e:
            logger.error(f"Failed to save session backup: {e}")
    
    def _draw_ui(self, frame: np.ndarray, pushup_data: Tuple, squat_data: Tuple, jump_data: Tuple) -> np.ndarray:
        """Draw comprehensive UI overlay on frame."""
        try:
            h, w = frame.shape[:2]
            
            # Extract data
            pushup_count, pushup_angle, pushup_metrics = pushup_data
            squat_count, squat_angle, squat_metrics = squat_data
            jump_count, jump_height, jump_metrics = jump_data
            
            # Calculate session metrics
            elapsed_time = time.time() - self.session_start_time if self.session_start_time else 0
            total_calories = (
                pushup_metrics.get('stats', {}).get('calories_burned', 0) +
                squat_metrics.get('stats', {}).get('calories_burned', 0) +
                jump_metrics.get('stats', {}).get('calories_burned', 0)
            )
            
            # Header
            cv2.rectangle(frame, (0, 0), (w, 120), (0, 0, 0), -1)
            cv2.putText(frame, "AI FITNESS TRACKER PRO", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 2)
            cv2.putText(frame, f"Session: {elapsed_time/60:.1f}min | FPS: {self.current_fps:.1f} | Calories: {total_calories:.1f}", 
                       (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Exercise counters with form scores
            y_start = 140
            exercises = [
                ("PUSHUPS", pushup_count, pushup_metrics.get('form_score', 0), pushup_metrics.get('state', ''), (0, 255, 0)),
                ("SQUATS", squat_count, squat_metrics.get('form_score', 0), squat_metrics.get('state', ''), (0, 255, 255)),
                ("JUMPS", jump_count, jump_metrics.get('height_meters', 0), jump_metrics.get('state', ''), (255, 0, 255))
            ]
            
            for i, (name, count, score, state, color) in enumerate(exercises):
                y = y_start + i * 60
                cv2.putText(frame, f"{name}: {count}", (20, y), cv2.FONT_HERSHEY_DUPLEX, 1, color, 2)
                
                if name == "JUMPS":
                    cv2.putText(frame, f"Max: {score:.2f}m | {state.upper()}", 
                               (250, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                else:
                    cv2.putText(frame, f"Form: {score:.1f}% | {state.upper()}", 
                               (250, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Real-time angles
            angle_y = y_start + 200
            cv2.putText(frame, f"Elbow: {pushup_angle:.1f}°", (20, angle_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Knee: {squat_angle:.1f}°", (20, angle_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Instructions
            instructions = [
                "Press 'q' to quit",
                "Press 'r' to reset counters",
                "Press 's' to save session",
                "Press 'p' to pause/resume"
            ]
            
            for i, instruction in enumerate(instructions):
                cv2.putText(frame, instruction, (w - 300, h - 100 + i * 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error drawing UI: {e}")
            return frame
    
    def start(self) -> None:
        """Start the fitness tracking session."""
        logger.info("Starting AI Fitness Tracker Pro...")
        
        if not self._initialize_camera():
            logger.error("Failed to initialize camera. Exiting.")
            return
        
        self._initialize_logging()
        self.session_start_time = time.time()
        self.running = True
        
        try:
            paused = False
            
            while self.running:
                if not paused:
                    ret, frame = self.cap.read()
                    if not ret:
                        logger.warning("Failed to read frame from camera")
                        break
                    
                    # Process frame
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = pose.process(frame_rgb)
                    
                    # Initialize default values
                    pushup_data = (0, 0, {})
                    squat_data = (0, 0, {})
                    jump_data = (0, 0, {})
                    
                    if results.pose_landmarks:
                        lm = results.pose_landmarks.landmark
                        
                        # Update all trackers
                        pushup_data = self.pushup_tracker.update(lm, frame)
                        squat_data = self.squat_tracker.update(lm, frame)
                        jump_data = self.vertical_jump_tracker.update(lm, frame)
                        
                        # Draw pose landmarks
                        mp_drawing.draw_landmarks(
                            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
                        )
                    
                    # Draw UI
                    frame = self._draw_ui(frame, pushup_data, squat_data, jump_data)
                    
                    # Save data point
                    current_time = time.time()
                    data_point = {
                        'timestamp': current_time,
                        'elapsed_time': current_time - self.session_start_time,
                        'fps': self.current_fps,
                        'pushup_count': pushup_data[0],
                        'pushup_angle': pushup_data[1],
                        'pushup_form_score': pushup_data[2].get('form_score', 0),
                        'pushup_state': pushup_data[2].get('state', ''),
                        'squat_count': squat_data[0],
                        'squat_angle': squat_data[1],
                        'squat_form_score': squat_data[2].get('form_score', 0),
                        'squat_state': squat_data[2].get('state', ''),
                        'jump_count': jump_data[0],
                        'jump_height_px': jump_data[1],
                        'jump_height_m': jump_data[2].get('height_meters', 0),
                        'jump_state': jump_data[2].get('state', ''),
                        'total_calories': (
                            pushup_data[2].get('stats', {}).get('calories_burned', 0) +
                            squat_data[2].get('stats', {}).get('calories_burned', 0) +
                            jump_data[2].get('stats', {}).get('calories_burned', 0)
                        )
                    }
                    
                    self._save_data_point(data_point)
                    self._auto_save_session()
                    self._update_fps_counter()
                
                # Display frame
                cv2.imshow("AI Fitness Tracker Pro", frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self._reset_counters()
                elif key == ord('s'):
                    self._save_session_backup()
                elif key == ord('p'):
                    paused = not paused
                    logger.info(f"Session {'paused' if paused else 'resumed'}")
                
        except KeyboardInterrupt:
            logger.info("Received keyboard interrupt")
        except Exception as e:
            logger.error(f"Unexpected error during tracking: {e}")
        finally:
            self.stop()
    
    def _reset_counters(self) -> None:
        """Reset all exercise counters."""
        self.pushup_tracker.count = 0
        self.squat_tracker.count = 0
        self.vertical_jump_tracker.jump_count = 0
        self.vertical_jump_tracker.max_displacement = 0
        logger.info("All counters reset")
    
    def stop(self) -> None:
        """Stop the fitness tracking session gracefully."""
        self.running = False
        
        if self.cap:
            self.cap.release()
        
        cv2.destroyAllWindows()
        
        # Save final session data
        if self.session_data:
            self._save_session_backup()
            self._generate_session_report()
        
        logger.info("Fitness tracking session ended gracefully")
    
    def _generate_session_report(self) -> None:
        """Generate a comprehensive session report."""
        try:
            if not self.session_data:
                return
            
            elapsed_time = time.time() - self.session_start_time if self.session_start_time else 0
            
            report = {
                'session_summary': {
                    'duration_minutes': elapsed_time / 60,
                    'total_pushups': self.pushup_tracker.count,
                    'total_squats': self.squat_tracker.count,
                    'total_jumps': self.vertical_jump_tracker.jump_count,
                    'total_calories': (
                        self.pushup_tracker.stats.calories_burned +
                        self.squat_tracker.stats.calories_burned +
                        self.vertical_jump_tracker.stats.calories_burned
                    ),
                    'avg_fps': np.mean([d.get('fps', 0) for d in self.session_data[-100:]]),
                    'data_points_collected': len(self.session_data)
                },
                'exercise_stats': {
                    'pushups': asdict(self.pushup_tracker.stats),
                    'squats': asdict(self.squat_tracker.stats),
                    'jumps': asdict(self.vertical_jump_tracker.stats)
                }
            }
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_file = Path(self.config.LOG_DIR) / f"session_report_{timestamp}.json"
            
            with open(report_file, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            logger.info(f"Session report saved: {report_file}")
            
            # Print summary to console
            print("\n" + "="*50)
            print("FITNESS SESSION SUMMARY")
            print("="*50)
            print(f"Duration: {elapsed_time/60:.1f} minutes")
            print(f"Pushups: {self.pushup_tracker.count}")
            print(f"Squats: {self.squat_tracker.count}")
            print(f"Jumps: {self.vertical_jump_tracker.jump_count}")
            print(f"Total Calories: {report['session_summary']['total_calories']:.1f}")
            print(f"Data points: {len(self.session_data)}")
            print("="*50)
            
        except Exception as e:
            logger.error(f"Failed to generate session report: {e}")

def main():
    """Main entry point."""
    try:
        tracker = FitnessTracker()
        tracker.start()
    except Exception as e:
        logger.error(f"Application failed to start: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
