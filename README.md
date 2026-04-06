# Real-Time Biometric Face Recognition & Spoof Detection

## Description
A robust, real-time biometric security pipeline that verifies user identity using cutting-edge deep learning models. The system enrolls users by extracting unique facial features and later authenticates them against a live webcam feed. To protect against presentation attacks (like holding up a photo or a phone screen), it incorporates a mathematical liveness detection mechanism.

## Features
- **Face Detection:** Accurate real-time face tracking using MTCNN.
- **Biometric Recognition:** High-precision facial embeddings generated via PyTorch and InceptionResnetV1 (FaceNet).
- **Stateful Verification:** Employs a 3-frame sequence verification protocol with adaptive cosine similarity thresholds.
- **Anti-Spoofing (Liveness Detection):**
  - *Laplacian Sharpness Variance:* Detects out-of-focus and 2D printed paper proxies.
  - *Fast Fourier Transform (FFT) Analysis:* Identifies high-frequency Moiré interference patterns from digital screens.

## Technologies Used
- **Language:** Python
- **Computer Vision:** OpenCV (`cv2`)
- **Deep Learning Framework:** PyTorch (`torch`)
- **Face Recognition Tools:** `facenet-pytorch`
- **Matrix Mathematics:** NumPy (`numpy`)

## Installation

1. **Get the Project:**
   Navigate into the project directory on your local machine.

2. **Install Dependencies:**
   Ensure you have Python installed, then run the pip installer:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

Execute the main pipeline script via your command prompt:
```bash
python main.py
```

**Interactive Menu:**
- **Enter 1:** Start the Enrollment Phase to capture and securely save your L2-normalized face fingerprint. 
- **Enter 2:** Start the Inference Phase to actively authenticate the live camera feed while running real-time anti-spoofing checks.
- **Enter 3:** Exit the system.

## Project Structure
```text
.
├── main.py              # Core logic, enrollment flow, inference loop, and spoof detection
├── requirements.txt     # List of required pip dependencies
└── fingerprint.pt       # Saved tensor matrix of enrolled face embeddings (Auto-generated)
```

## Notes / Limitations
- **Lighting Sensitivity:** Heavy backlighting or extreme dark environments can reduce similarity scores and potentially mis-trigger liveness calculations.
- **Glasses:** Thick rimmed glasses or severe lens glares might lower confidence margins; the system provides on-screen prompts to remove them if undetected.
- **Hardware Acceleration:** PyTorch will automatically compile to use a CUDA-enabled GPU if detected on your machine, drastically increasing frame rates. It will seamlessly fall back to the CPU if no GPU is found.
