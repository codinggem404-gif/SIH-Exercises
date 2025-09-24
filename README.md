# AI Fitness Tracker Pro v2.0.0

## 🏋️‍♂️ Production-Ready AI Fitness Tracking System

A comprehensive, enterprise-grade fitness tracking application using MediaPipe pose estimation with advanced features including form analysis, session tracking, and robust error handling.

## 🚀 Key Features

### 💪 Exercise Tracking
- **Advanced Pushup Detection** with form scoring (0-100%)
- **Smart Squat Analysis** with proper depth detection  
- **Vertical Jump Tracking** with auto-calibration and height measurement
- **Real-time Angle Calculation** for all major joints
- **State Machine Logic** for accurate exercise counting

### 📊 Performance Analytics
- **Form Quality Scoring** for pushups and squats
- **Calorie Burn Estimation** for each exercise type
- **Session Duration Tracking** 
- **Real-time FPS Monitoring**
- **Comprehensive Statistics** with best scores and averages

### 💾 Data Management
- **CSV Logging** with comprehensive metrics
- **JSON Session Backups** with full exercise statistics
- **Auto-Save Functionality** every 30 seconds
- **Session Reports** with detailed analytics
- **Graceful Error Handling** with proper logging

### 🎮 User Interface
- **Professional Real-time Display** with exercise counters
- **Form Score Indicators** showing technique quality
- **Interactive Controls** (pause/resume, reset, save)
- **Visual Pose Landmarks** with MediaPipe rendering
- **Status Information** (FPS, calories, session time)

### 🛡️ Production Features
- **Signal Handling** for graceful shutdown (Ctrl+C)
- **Robust Error Handling** with fallback mechanisms
- **Camera Optimization** with latency reduction
- **Memory Management** with efficient data structures
- **Logging System** with file and console output

## 📋 Requirements

### System Requirements
- **Python 3.8+**
- **Webcam** (USB or built-in)
- **Windows/Mac/Linux** supported

### Dependencies
```bash
pip install opencv-python==4.8.0.76
pip install mediapipe>=0.10.0
pip install numpy==1.24.3
pip install tensorflow==2.13.0
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
# Create virtual environment (recommended)
python -m venv fitness_env
source fitness_env/bin/activate  # On Windows: fitness_env\\Scripts\\activate

# Install required packages
pip install opencv-python==4.8.0.76 mediapipe numpy tensorflow==2.13.0
```

### 2. Run the Application
```bash
python fitness_tracker_pro.py
```

### 3. Controls
- **'q'** - Quit application
- **'r'** - Reset all counters
- **'s'** - Save session backup
- **'p'** - Pause/Resume tracking

## 📊 Exercise Detection

### Pushup Detection
- **Down Threshold:** 140° elbow angle
- **Up Threshold:** 170° elbow angle
- **Hold Time:** 0.3 seconds (prevents false positives)
- **Form Scoring:** Based on ideal 90° down position

### Squat Detection  
- **Down Threshold:** 120° knee angle
- **Up Threshold:** 170° knee angle
- **Hold Time:** 0.4 seconds
- **Form Scoring:** Based on ideal 90° squat depth

### Vertical Jump Detection
- **Auto-Calibration:** 30 frames for baseline
- **Jump Threshold:** 40 pixels displacement
- **Landing Detection:** -15 pixels threshold
- **Height Conversion:** Pixel-to-meter estimation

## 📁 Output Files

### CSV Logs
Location: `fitness_logs/fitness_session_YYYYMMDD_HHMMSS.csv`

Columns include:
- Timestamp and elapsed time
- FPS performance metrics
- Exercise counts and angles
- Form scores and states
- Calorie calculations

### JSON Backups
Location: `fitness_backups/session_backup_YYYYMMDD_HHMMSS.json`

Contains:
- Session summary statistics
- Exercise-specific metrics
- Performance analytics
- Data point counts

### Session Reports
Location: `fitness_logs/session_report_YYYYMMDD_HHMMSS.json`

Includes:
- Complete session analysis
- Average performance metrics
- Detailed exercise statistics

## ⚙️ Configuration

### Camera Settings
```python
FRAME_WIDTH = 1280      # Camera resolution width
FRAME_HEIGHT = 720      # Camera resolution height  
FPS_TARGET = 30         # Target frames per second
VIDEO_SOURCE = 0        # Camera index (0 for default)
```

### Detection Thresholds
```python
MIN_DETECTION_CONFIDENCE = 0.7  # MediaPipe pose detection
MIN_TRACKING_CONFIDENCE = 0.7   # MediaPipe pose tracking
AUTO_SAVE_INTERVAL = 30          # Auto-save frequency (seconds)
```

## 🏗️ Architecture

### Class Structure
- **`FitnessTracker`** - Main application controller
- **`PushupTracker`** - Pushup detection and analysis
- **`SquatTracker`** - Squat detection and form scoring
- **`VerticalJumpTracker`** - Jump detection with calibration
- **`ExerciseStats`** - Statistics data structure
- **`Config`** - Application configuration

### Key Components
1. **MediaPipe Integration** - Pose landmark detection
2. **Computer Vision Processing** - Real-time video analysis
3. **Data Pipeline** - CSV/JSON logging and storage
4. **UI Rendering** - Professional overlay system
5. **Error Handling** - Comprehensive exception management

## 🔧 Troubleshooting

### Common Issues

**Camera Not Opening:**
```bash
# Check camera permissions
# Try different VIDEO_SOURCE values (0, 1, 2...)
# Ensure no other apps are using the camera
```

**MediaPipe Warnings:**
```
# These are normal and don't affect functionality:
# - "Feedback manager requires a single signature inference"
# - "Using NORM_RECT without IMAGE_DIMENSIONS"
```

**Dependency Conflicts:**
```bash
# Use specific versions as listed in requirements
pip install opencv-python==4.8.0.76
pip install tensorflow==2.13.0  
pip install numpy==1.24.3
```

## 📈 Performance Optimization

### Tips for Best Results
1. **Good Lighting** - Ensure adequate illumination
2. **Clear Background** - Avoid cluttered backgrounds  
3. **Full Body Visible** - Keep entire body in frame
4. **Stable Camera** - Mount camera for consistent view
5. **Proper Distance** - Stand 6-8 feet from camera

### System Requirements
- **CPU:** Multi-core processor recommended
- **RAM:** 8GB minimum, 16GB recommended
- **Storage:** 1GB free space for logs
- **Camera:** 720p minimum, 1080p preferred

## 🆕 Version History

### v2.0.0 (Latest)
- ✅ Production-ready architecture
- ✅ Advanced form scoring system
- ✅ Comprehensive error handling  
- ✅ Professional UI/UX
- ✅ Auto-calibration features
- ✅ Session backup system
- ✅ Graceful shutdown handling

### v1.0.0 (Previous)
- Basic exercise detection
- Simple counting system
- Basic CSV logging

## 🤝 Contributing

We welcome contributions! Areas for enhancement:
- Additional exercise types (sit-ups, burpees, etc.)
- Machine learning model integration
- Mobile app companion
- Cloud synchronization
- Advanced analytics dashboard

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Support

For issues, questions, or feature requests:
- Create an issue on GitHub
- Contact the development team
- Check the troubleshooting section

---

**Made with ❤️ by the AI Fitness Team**

*Transform your fitness journey with AI-powered precision tracking!*