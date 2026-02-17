# 🏭 Production Line Vision Recognition System

> Real-time computer vision system for automated carton information extraction in manufacturing environments

## 📋 Project Overview

An internal vision recognition system deployed on production lines to automatically extract carton information. The system processes real-time RTSP video streams, performs object detection and OCR, and integrates with databases for ERP usage.

**System Features:**
- Automated recognition workflow to ensure accurate quantity tracking
- Multi-channel RTSP real-time stream processing
- Automatic extraction of multiple key fields from carton labels
- Recognition results directly written to database for ERP integration
- Management interface for human review and correction

---

## 🎯 Core Features

### 1. Multi-Camera Real-Time Recognition
- Concurrent processing of multiple RTSP streams (currently supports 2 production lines)
- Multi-threaded video capture with automatic reconnection mechanism
- Preset angle rotation and region of interest extraction

### 2. Intelligent Information Extraction
Automatically extracts multiple key fields from carton labels, including:
- Order number
- Product part number
- Specification information
- Carton number and total cartons

### 3. Advanced OCR Processing Pipeline
```
RTSP Stream → YOLO Detection → Region Extraction → 
→ RapidOCR → Text Processing → Validation → Database
```

**Technical Highlights:**
- Custom-trained YOLO object detection model (for different label orientations)
- Multi-stage text processing with regex patterns optimized for industrial labels
- Intelligent error correction (automatic correction logic for OCR character misreads)

### 4. Web Management Interface
- Internal management tool developed with Streamlit
- For database querying, image viewing, and data correction
- Provides image and recognition result display for manual review

### 5. Production-Ready Deployment
- Systemd service integration with automatic startup
- Centralized logging via `journalctl`
- Configuration via `.env` environment variables

---

## 🏗️ System Architecture

```
┌─────────────────┐         ┌──────────────────┐
│  RTSP Cameras   │────────▶│  Linux Server    │
│  (Production    │         │  (Ubuntu 24.04)  │
│   Lines)        │         │                  │
└─────────────────┘         │  ┌────────────┐  │
                            │  │ YOLO v10   │  │
┌─────────────────┐         │  │ Detection  │  │
│  Tailscale VPN  │◀────────│  └────────────┘  │
│  Remote Access  │         │                  │
└─────────────────┘         │  ┌────────────┐  │
                            │  │ RapidOCR   │  │
┌─────────────────┐         │  │ Recognition│  │
│  SQL Server     │◀────────│  └────────────┘  │
│  (Database)     │         │                  │
└─────────────────┘         │  ┌────────────┐  │
                            │  │ Streamlit  │  │
┌─────────────────┐         │  │ Dashboard  │  │
│  File Server    │◀────────│  └────────────┘  │
│  (Images)       │         └──────────────────┘
└─────────────────┘
```

**Data Flow:**
1. Dedicated threads capture RTSP streams
2. YOLO detects label regions (bounding boxes)
3. Extracted regions processed by RapidOCR
4. Custom text processing extracts structured data
5. Validation and scoring logic ensures quality
6. Results stored in SQL Server + local images
7. Streamlit interface for human review/correction

---

## 💻 Technology Stack

| Category | Technology |
|----------|-----------|
| **Object Detection** | YOLO v10 (custom trained) |
| **OCR Engine** | RapidOCR (ONNX runtime) |
| **Backend** | Python 3.10.14, OpenCV, SQLAlchemy |
| **Frontend** | Streamlit |
| **Database** | Microsoft SQL Server |
| **Image Processing** | Threading, Queue-based architecture |
| **Deployment** | Systemd, Conda, Bash |
| **Networking** | Tailscale VPN, SSH tunneling |

---

## 🚀 Core Technical Implementations

### 1. Multi-Threaded RTSP Capture
```python
class ThreadedRTSP:
    """
    Non-blocking RTSP stream capture with automatic reconnection.
    Solves frame lag issues in OpenCV's default capture.
    """
    pass
```
**Why?** Standard `cv2.VideoCapture.read()` blocks, causing frame buildup. This implementation:
- Captures frames in separate thread
- Always returns latest frame (drops old frames)
- Auto-reconnects on stream failure

### 2. Smart Text Processing
```python
def text_processing(lines_list, label, came_no):
    """
    Multi-pattern regex matching with intelligent fallbacks.
    Handles OCR errors and format variations.
    
    Key functionalities:
    - Extract structured fields from OCR text
    - Handle common OCR misreads (e.g., digit/letter confusion)
    - Multiple pattern matching (strict mode → lenient mode)
    - Logic validation and error correction
    """
    pass
```

- Progressive fallback strategy (strict → lenient patterns)
- OCR error correction (character similarity judgment and correction)
- Context-aware validation (e.g., carton number must be ≤ total cartons)

### 3. Queue-Based Database Insertion
```python
def saver_loop(engine, save_q, base_save_path, came_no):
    """
    Batch insertion to database from queue.
    Prevents blocking main recognition loop.
    """
    pass
```

- Decouples I/O from processing pipeline
- Batch writes improve efficiency
- Graceful shutdown handling

---

## 📊 System Characteristics

| Characteristic | Description |
|----------------|-------------|
| **Recognition Method** | YOLO object detection + RapidOCR text recognition |
| **Processing Mode** | Real-time streaming (non-batch) |
| **Data Storage** | SQL Server + local image files |
| **System Stability** | Systemd service management with auto-restart |
| **Camera Support** | Currently 2 cameras (architecture supports scaling) |
| **Deduplication** | Same data within 5 minutes not written twice |

---

## 🛠️ Project Structure

```
project/
├── same.py              # Shared utilities (RTSP, OCR, DB saver)
├── usa.py               # Production line A
├── jap.py               # Production line B
├── st.py                # Streamlit web interface
├── service.sh           # Systemd service script
├── .env                 # Environment configuration
├── yolo_model/          # YOLO models
└── clean.py             # Image cleanup
```

---

## 🔧 Setup & Deployment

### Prerequisites
```bash
# Install Conda (if not already installed)
conda create -n image_recognition python=3.10.14
conda activate image_recognition

# Install dependencies
pip install -r requirements.txt
```

### Configuration
```bash
# .env file
DB_SERVER=server
DB_USER=user
DB_PASSWORD=password

RTSP_PATH=rtsp://<admin>:<password>@<ip>:<port>/...
YOLO_PATH=./YOLO_PATH
DET_MODEL_PATH=/path/to/paddle/det
REC_MODEL_PATH=/path/to/paddle/rec
```

### Run as Service
```bash
# Install service
sudo cp multi-cam.service /etc/systemd/system/
sudo systemctl enable multi-cam.service
sudo systemctl start multi-cam.service

# View logs
journalctl -u multi-cam.service -f
```

### Access Dashboard
```bash
# Start Streamlit
python -m streamlit run st.py

# Access via browser
http://<ip>:<port>
```

---

## 🧪 Model Training Pipeline

### 1. Data Collection
- Record RTSP streams using VLC
- Capture samples (100+ per label type)

### 2. Data Annotation
- Use [Roboflow](https://roboflow.com/) for labeling
- Label classes: [...]
- Export in YOLO format

### 3. Training
```bash
yolo train detect model=yolov10x.pt data=data.yaml imgsz=640 device=0 epochs=100 batch=16
```

### 4. Evaluation & Iteration
- Monitor mAP@50, mAP@50-95 metrics
- Test on real production streams
- Collect failure cases for retraining

---

## 🎓 Key Learnings & Challenges

### 1. **Handling OCR Variability**

**Solution:** 
- Multi-pattern regex with progressive fallback
- OCR error correction heuristics (e.g., 'B' vs '8')
- Confidence scoring for low-quality reads

### 2. **Real-Time Performance**
**Challenge:** Processing lag causes frame buildup

**Solution:**
- Multi-threaded RTSP capture (always get latest frame)
- Queue-based DB insertion (non-blocking)
- CUDA acceleration for YOLO inference

### 3. **System Stability**
**Requirement:** System needs to run for extended periods

**Implementation:**
- Systemd service management with auto-restart on failures
- Comprehensive logging for troubleshooting

### 4. **Data Quality Assurance**
**Challenge:** Some cartons have obstructed, inverted, or missing OCR fields

**Solution:**
- Confidence scoring system flags low-quality recognition results
- Web interface for manual correction
- Complete image records for post-verification

---

## 🔮 Potential Optimization Directions

**Model Improvements:**
- **YOLO Model Optimization**: Continuously collect new data to expand training dataset for improved detection stability
- **OCR Engine Upgrade**:
    - Await RapidOCR release compatible with DGX
    - Consider fine-tuning OCR model for specific fonts
    - Evaluate reinforcement learning approaches for text recognition

**System Optimization:**
- **Recognition Speed**: Evaluate GPU acceleration options (current recognition rate is 95% under optimal conditions)

> Note: Current system achieves 95% recognition rate under normal conditions (correct placement, no obstruction, stable network). Main optimization focus is continuous model improvement.

---

## 📈 System Value

### **Core Purpose**

**Problem Solved:** Verify daily production carton count and compare with backend data

**Before Implementation:** 
- Required manual counting or recording of cartons
- Prone to missing counts leading to backend data inconsistencies

**After Implementation:**
- Automatically records every carton that passes through
- Complete image and database records for verification
- Easy comparison with ERP backend data

### **Practical Benefits**
- ✅ Automated carton counting and recording
- ✅ Provides image evidence for dispute resolution
- ✅ Digitized data for future analysis

---

## 👤 Author

**[Chia-Hua Chuang]**
- AI Engineer
- Specialties: Computer Vision, AI Agents
- Github: []
- Email: [asd00a477@gmail.com]

---