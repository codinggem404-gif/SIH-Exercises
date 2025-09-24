#!/usr/bin/env python3
"""
AI Fitness Tracker Pro - Production Ready Version
Author: Fitness AI Team
Version: 2.0.0

A comprehensive fitness tracking application using MediaPipe pose estimation
with advanced features including form analysis, session tracking, and robust error handling.
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import csv
import os
import json
import logging
import signal
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List
import threading
from dataclasses import dataclass, asdict

# -------------------------------
# CONFIGURATION
# -------------------------------
@dataclass
class Config:
    """Application configuration settings."""
    VIDEO_SOURCE: int = 0
    SAVE_LOGS: bool = True
    LOG_DIR: str = "fitness_logs"
    BACKUP_DIR: str = "fitness_backups"
    MIN_DETECTION_CONFIDENCE: float = 0.7
    MIN_TRACKING_CONFIDENCE: float = 0.7
    FRAME_WIDTH: int = 1280
    FRAME_HEIGHT: int = 720
    FPS_TARGET: int = 30
    AUTO_SAVE_INTERVAL: int = 30  # seconds
    
config = Config()

# Create directories
for directory in [config.LOG_DIR, config.BACKUP_DIR]:
    Path(directory).mkdir(exist_ok=True)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'{config.LOG_DIR}/app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# MediaPipe initialization with error handling
try:
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    pose = mp_pose.Pose(
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        model_complexity=1,
        smooth_landmarks=True
    )
    logger.info("MediaPipe initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize MediaPipe: {e}")
    sys.exit(1)

# -------------------------------
# UTILITY FUNCTIONS
# -------------------------------
def calculate_angle(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    """Calculate angle between 3 points with robust error handling."""
    try:
        a, b, c = np.array(a), np.array(b), np.array(c)
        ba = a - b
        bc = c - b
        
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        
        if norm_ba < 1e-7 or norm_bc < 1e-7:
            return 180.0
            
        cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        angle = np.arccos(cosine_angle)
        return np.degrees(angle)
    except Exception as e:
        logger.warning(f"Error calculating angle: {e}")
        return 180.0

def get_landmark_coords(lm, frame: np.ndarray, landmark) -> Tuple[float, float]:
    """Return pixel coordinates of landmark with bounds checking."""
    try:
        h, w = frame.shape[:2]
        x = lm[landmark].x * w
        y = lm[landmark].y * h
        
        x = max(0, min(w-1, x))
        y = max(0, min(h-1, y))
        
        return (x, y)
    except Exception as e:
        logger.warning(f"Error getting landmark coordinates: {e}")
        return (0, 0)

def get_landmark_visibility(lm, landmark) -> float:
    """Get landmark visibility score."""
    try:
        return lm[landmark].visibility
    except:
        return 0.0

# -------------------------------
# EXERCISE TRACKING CLASSES
# -------------------------------
@dataclass
class ExerciseStats:
    """Statistics for exercise tracking."""
    count: int = 0
    total_time: float = 0.0
    avg_duration: float = 0.0
    best_form_score: float = 0.0
    calories_burned: float = 0.0

class PushupTracker:
    """Advanced pushup tracking with form analysis."""
    
    def __init__(self):
        self.state = "up"
        self.count = 0
        self.stats = ExerciseStats()
        self.last_transition_time = time.time()
        self.form_scores = []
        self.min_visibility = 0.5
        
        # Thresholds
        self.down_threshold = 140
        self.up_threshold = 170
        self.hold_time = 0.3
        
    def _calculate_form_score(self, angles: Dict[str, float], visibility_scores: Dict[str, float]) -> float:
        """Calculate form quality score (0-100)."""
        try:
            min_visibility = min(visibility_scores.values())
            if min_visibility < self.min_visibility:
                return 0.0
                
            elbow_angle = angles.get('elbow', 180)
            
            if self.state == "down":
                form_score = max(0, 100 - abs(elbow_angle - 90) * 2)
            else:
                form_score = max(0, 100 - abs(elbow_angle - 180) * 1)
                
            return min(100, form_score)
        except Exception as e:
            logger.warning(f"Error calculating form score: {e}")
            return 0.0
    
    def update(self, lm, frame: np.ndarray) -> Tuple[int, float, Dict[str, Any]]:
        """Update pushup tracking with comprehensive metrics."""
        try:
            left_shoulder = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_SHOULDER)
            left_elbow = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_ELBOW)
            left_wrist = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_WRIST)
            
            visibility_scores = {
                'shoulder': get_landmark_visibility(lm, mp_pose.PoseLandmark.LEFT_SHOULDER),
                'elbow': get_landmark_visibility(lm, mp_pose.PoseLandmark.LEFT_ELBOW),
                'wrist': get_landmark_visibility(lm, mp_pose.PoseLandmark.LEFT_WRIST)
            }
            
            elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
            angles = {'elbow': elbow_angle}
            
            form_score = self._calculate_form_score(angles, visibility_scores)
            
            current_time = time.time()
            time_in_state = current_time - self.last_transition_time
            
            if (elbow_angle <= self.down_threshold and 
                self.state == "up" and 
                time_in_state >= self.hold_time):
                
                self.state = "down"
                self.last_transition_time = current_time
                
            elif (elbow_angle >= self.up_threshold and 
                  self.state == "down" and 
                  time_in_state >= self.hold_time):
                
                self.state = "up"
                self.count += 1
                self.last_transition_time = current_time
                
                if form_score > 0:
                    self.form_scores.append(form_score)
                    self.stats.best_form_score = max(self.stats.best_form_score, form_score)
                    self.stats.avg_duration = np.mean(self.form_scores) if self.form_scores else 0
                    self.stats.calories_burned = self.count * 0.32
            
            metrics = {
                'angle': elbow_angle,
                'form_score': form_score,
                'state': self.state,
                'visibility': min(visibility_scores.values()),
                'stats': asdict(self.stats)
            }
            
            return self.count, elbow_angle, metrics
            
        except Exception as e:
            logger.error(f"Error in pushup tracking: {e}")
            return self.count, 0, {}

class SquatTracker:
    """Advanced squat tracking with form analysis."""
    
    def __init__(self):
        self.state = "up"
        self.count = 0
        self.stats = ExerciseStats()
        self.last_transition_time = time.time()
        self.form_scores = []
        self.min_visibility = 0.5
        
        self.down_threshold = 120
        self.up_threshold = 170
        self.hold_time = 0.4
        
    def _calculate_form_score(self, angles: Dict[str, float], visibility_scores: Dict[str, float]) -> float:
        """Calculate squat form quality score."""
        try:
            min_visibility = min(visibility_scores.values())
            if min_visibility < self.min_visibility:
                return 0.0
                
            knee_angle = angles.get('knee', 180)
            
            if self.state == "down":
                form_score = max(0, 100 - abs(knee_angle - 90) * 2)
            else:
                form_score = max(0, 100 - abs(knee_angle - 180) * 1)
                
            return min(100, form_score)
        except Exception as e:
            logger.warning(f"Error calculating squat form score: {e}")
            return 0.0
    
    def update(self, lm, frame: np.ndarray) -> Tuple[int, float, Dict[str, Any]]:
        """Update squat tracking with comprehensive metrics."""
        try:
            left_hip = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_HIP)
            left_knee = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_KNEE)
            left_ankle = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_ANKLE)
            
            visibility_scores = {
                'hip': get_landmark_visibility(lm, mp_pose.PoseLandmark.LEFT_HIP),
                'knee': get_landmark_visibility(lm, mp_pose.PoseLandmark.LEFT_KNEE),
                'ankle': get_landmark_visibility(lm, mp_pose.PoseLandmark.LEFT_ANKLE)
            }
            
            knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
            angles = {'knee': knee_angle}
            
            form_score = self._calculate_form_score(angles, visibility_scores)
            
            current_time = time.time()
            time_in_state = current_time - self.last_transition_time
            
            if (knee_angle <= self.down_threshold and 
                self.state == "up" and 
                time_in_state >= self.hold_time):
                
                self.state = "down"
                self.last_transition_time = current_time
                
            elif (knee_angle >= self.up_threshold and 
                  self.state == "down" and 
                  time_in_state >= self.hold_time):
                
                self.state = "up"
                self.count += 1
                self.last_transition_time = current_time
                
                if form_score > 0:
                    self.form_scores.append(form_score)
                    self.stats.best_form_score = max(self.stats.best_form_score, form_score)
                    self.stats.avg_duration = np.mean(self.form_scores) if self.form_scores else 0
                    self.stats.calories_burned = self.count * 0.42
            
            metrics = {
                'angle': knee_angle,
                'form_score': form_score,
                'state': self.state,
                'visibility': min(visibility_scores.values()),
                'stats': asdict(self.stats)
            }
            
            return self.count, knee_angle, metrics
            
        except Exception as e:
            logger.error(f"Error in squat tracking: {e}")
            return self.count, 0, {}

class VerticalJumpTracker:
    """Advanced vertical jump tracking with auto-calibration."""
    
    def __init__(self):
        self.initial_hip_y = None
        self.max_displacement = 0
        self.jump_count = 0
        self.state = "ground"
        self.stats = ExerciseStats()
        self.jump_heights = []
        self.calibration_frames = 30
        self.frame_count = 0
        self.min_visibility = 0.7
        
        self.jump_threshold = 40
        self.landing_threshold = -15
        self.pixel_to_meter = 0.005
        
    def _auto_calibrate(self, hip_y: float) -> None:
        """Auto-calibrate based on initial frames."""
        if self.frame_count < self.calibration_frames:
            if self.initial_hip_y is None:
                self.initial_hip_y = hip_y
            else:
                self.initial_hip_y = (self.initial_hip_y * self.frame_count + hip_y) / (self.frame_count + 1)
            self.frame_count += 1
    
    def update(self, lm, frame: np.ndarray) -> Tuple[int, float, Dict[str, Any]]:
        """Update vertical jump tracking with comprehensive metrics."""
        try:
            hip_coords = get_landmark_coords(lm, frame, mp_pose.PoseLandmark.LEFT_HIP)
            hip_y = hip_coords[1]
            
            visibility = get_landmark_visibility(lm, mp_pose.PoseLandmark.LEFT_HIP)
            if visibility < self.min_visibility:
                return self.jump_count, self.max_displacement, {}
            
            if self.frame_count < self.calibration_frames:
                self._auto_calibrate(hip_y)
                return self.jump_count, self.max_displacement, {'calibrating': True}
            
            displacement = self.initial_hip_y - hip_y
            current_time = time.time()
            
            if displacement > self.jump_threshold and self.state == "ground":
                self.state = "airborne"
                self.jump_start_time = current_time
                
            elif displacement < self.landing_threshold and self.state == "airborne":
                self.state = "ground"
                self.jump_count += 1
                
                if hasattr(self, 'jump_start_time'):
                    jump_height_meters = self.max_displacement * self.pixel_to_meter
                    self.jump_heights.append(jump_height_meters)
                    self.stats.best_form_score = max(self.jump_heights) if self.jump_heights else 0
                    self.stats.avg_duration = np.mean(self.jump_heights) if self.jump_heights else 0
                    self.stats.calories_burned = self.jump_count * 0.2
                
                self.max_displacement = 0
                
            if displacement > self.max_displacement:
                self.max_displacement = displacement
            
            metrics = {
                'displacement': displacement,
                'max_height': self.max_displacement,
                'height_meters': self.max_displacement * self.pixel_to_meter,
                'state': self.state,
                'visibility': visibility,
                'stats': asdict(self.stats)
            }
            
            return self.jump_count, self.max_displacement, metrics
            
        except Exception as e:
            logger.error(f"Error in jump tracking: {e}")
            return self.jump_count, 0, {}

# -------------------------------
# MAIN FITNESS TRACKER CLASS
# -------------------------------
class FitnessTracker:
    """Main fitness tracking application with production-ready features."""
    
    def __init__(self):
        self.config = config
        self.running = False
        self.cap = None
        self.session_start_time = None
        self.last_save_time = time.time()
        
        self.pushup_tracker = PushupTracker()
        self.squat_tracker = SquatTracker()
        self.vertical_jump_tracker = VerticalJumpTracker()
        
        self.session_data = []
        self.log_file = None
        
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        self.stop()
    
    def _initialize_camera(self) -> bool:
        """Initialize camera with optimal settings."""
        try:
            self.cap = cv2.VideoCapture(self.config.VIDEO_SOURCE)
            if not self.cap.isOpened():
                logger.error("Failed to open camera")
                return False
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS, self.config.FPS_TARGET)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            logger.info(f"Camera initialized: {self.config.FRAME_WIDTH}x{self.config.FRAME_HEIGHT} @ {self.config.FPS_TARGET}fps")
            return True
            
        except Exception as e:
            logger.error(f"Camera initialization failed: {e}")
            return False
    
    def _initialize_logging(self) -> None:
        """Initialize CSV logging with comprehensive headers."""
        if self.config.SAVE_LOGS:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_file = Path(self.config.LOG_DIR) / f"fitness_session_{timestamp}.csv"
            
            headers = [
                'timestamp', 'elapsed_time', 'fps',
                'pushup_count', 'pushup_angle', 'pushup_form_score', 'pushup_state',
                'squat_count', 'squat_angle', 'squat_form_score', 'squat_state',
                'jump_count', 'jump_height_px', 'jump_height_m', 'jump_state',
                'total_calories', 'session_quality_score'
            ]
            
            with open(self.log_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(headers)
            
            logger.info(f"Logging initialized: {self.log_file}")
    
    def _update_fps_counter(self) -> None:
        """Update FPS calculation."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def _save_data_point(self, data: Dict[str, Any]) -> None:
        """Save data point to CSV and session data."""
        self.session_data.append(data)
        
        if self.config.SAVE_LOGS and self.log_file:
            try:
                with open(self.log_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        data['timestamp'], data['elapsed_time'], data['fps'],
                        data['pushup_count'], data['pushup_angle'], data.get('pushup_form_score', 0), data.get('pushup_state', ''),
                        data['squat_count'], data['squat_angle'], data.get('squat_form_score', 0), data.get('squat_state', ''),
                        data['jump_count'], data['jump_height_px'], data.get('jump_height_m', 0), data.get('jump_state', ''),
                        data.get('total_calories', 0), data.get('session_quality_score', 0)
                    ])
            except Exception as e:
                logger.error(f"Failed to save data point: {e}")
    
    def _auto_save_session(self) -> None:
        """Auto-save session data periodically."""
        current_time = time.time()
        if current_time - self.last_save_time >= self.config.AUTO_SAVE_INTERVAL:
            self._save_session_backup()
            self.last_save_time = current_time
    
    def _save_session_backup(self) -> None:
        """Save session backup in JSON format."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_file = Path(self.config.BACKUP_DIR) / f"session_backup_{timestamp}.json"
            
            session_summary = {
                'session_start': self.session_start_time,
                'duration': time.time() - self.session_start_time if self.session_start_time else 0,
                'pushups': self.pushup_tracker.count,
                'squats': self.squat_tracker.count,
                'jumps': self.vertical_jump_tracker.jump_count,
                'pushup_stats': asdict(self.pushup_tracker.stats),
                'squat_stats': asdict(self.squat_tracker.stats),
                'jump_stats': asdict(self.vertical_jump_tracker.stats),
                'data_points': len(self.session_data)
            }
            
            with open(backup_file, 'w') as f:
                json.dump(session_summary, f, indent=2, default=str)
            
            logger.info(f"Session backup saved: {backup_file}")
            
        except Exception as e:
            logger.error(f"Failed to save session backup: {e}")
    
    def _draw_ui(self, frame: np.ndarray, pushup_data: Tuple, squat_data: Tuple, jump_data: Tuple) -> np.ndarray:
        """Draw comprehensive UI overlay on frame."""
        try:
            h, w = frame.shape[:2]
            
            pushup_count, pushup_angle, pushup_metrics = pushup_data
            squat_count, squat_angle, squat_metrics = squat_data
            jump_count, jump_height, jump_metrics = jump_data
            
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
            
            # Exercise counters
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
                    
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = pose.process(frame_rgb)
                    
                    pushup_data = (0, 0, {})
                    squat_data = (0, 0, {})
                    jump_data = (0, 0, {})
                    
                    if results.pose_landmarks:
                        lm = results.pose_landmarks.landmark
                        
                        pushup_data = self.pushup_tracker.update(lm, frame)
                        squat_data = self.squat_tracker.update(lm, frame)
                        jump_data = self.vertical_jump_tracker.update(lm, frame)
                        
                        mp_drawing.draw_landmarks(
                            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
                        )
                    
                    frame = self._draw_ui(frame, pushup_data, squat_data, jump_data)
                    
                    # Save data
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
                
                cv2.imshow("AI Fitness Tracker Pro", frame)
                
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
            
            # Print summary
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