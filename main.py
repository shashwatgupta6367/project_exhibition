import cv2
import torch
import torch.nn.functional as F
import numpy as np
import os
from facenet_pytorch import MTCNN, InceptionResnetV1
from collections import defaultdict


def is_spoof(face_crop, laplacian_thresh=20.0, fft_thresh=35.0, use_fft=True, debug=False):
    """
    Mathematical Liveness Detection checking for 2D flat structures.
    Identifies blurry out-of-focus printed papers and Moiré grids of LCD screens.
    """
    if face_crop is None or face_crop.size == 0:
        return True
        
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    
    # 1. Laplacian Sharpness Variance (Detecting blurry/flat proxies)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    is_blurry = lap_var < laplacian_thresh
        
    # 2. Fast Fourier Transform Matrix Check (Detecting Digital Screens)
    is_screen = False
    high_freq_mean = 0.0
    
    if use_fft:
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        mag_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
        
        # Mask out the core low frequencies in the direct center 
        r, c = gray.shape
        cy, cx = r // 2, c // 2
        mag_spectrum[max(0, cy-20):min(r, cy+20), max(0, cx-20):min(c, cx+20)] = 0
        
        high_freq_mean = np.mean(mag_spectrum)
        is_screen = high_freq_mean > fft_thresh

    # Debugging Output
    if debug:
        print(f"[Spoof Debug] Lap. Var: {lap_var:.2f} | FFT Mean: {high_freq_mean:.2f} | Blurry? {is_blurry} | Screen? {is_screen}")
    
    # Combine Both Checks via Scoring System
    spoof_score = 0
    if is_blurry:
        spoof_score += 1
    if is_screen:
        spoof_score += 1
        
    # Strict mode: Only mark as spoof if BOTH conditions indicate spoof 
    # (Significantly reduces false positives on legitimate users)
    return spoof_score >= 2


def enroll(mtcnn, resnet_jit, device, fingerprint_path):
    print("\n--- ENROLLMENT PHASE ---")
    print("Press 'E' to capture your Face Fingerprint. Press 'Q' to return to menu.")
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, _ = mtcnn.detect(img_rgb)
        
        display_frame = frame.copy()
        spoof_flag = False
        
        if boxes is not None:
            if len(boxes) == 1:
                x1, y1, x2, y2 = map(int, boxes[0])
                fh, fw, _ = frame.shape
                
                # Protect crop boundaries
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(fw, x2), min(fh, y2)
                face_crop = frame[cy1:cy2, cx1:cx2]
                
                spoof_flag = is_spoof(face_crop)
                
                if spoof_flag:
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(display_frame, "[SPOOF DETECTED] Present a real Live Face", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                    cv2.putText(display_frame, "Ready to Enroll 1 Face", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            else:
                spoof_flag = True # Lock enrollment
                cv2.putText(display_frame, "ERROR: Multiple faces detected! Keep only 1 face in frame.", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.imshow('Enrollment Phase', display_frame)
        key = cv2.waitKey(1) & 0xFF
        
        # Only allow enroll extraction if it's 1 face natively, and hasn't tripped the mathematical spoof block
        if key == ord('e') and boxes is not None and len(boxes) == 1 and not spoof_flag:
            faces = mtcnn(img_rgb)
            if faces is not None:
                with torch.no_grad():
                    # L2 Normalize the fingerprints for Cosine Similarity
                    fingerprints = resnet_jit(faces.to(device))
                    fingerprints = F.normalize(fingerprints, p=2, dim=1)

                if os.path.exists(fingerprint_path):
                    print("[DEBUG] Loading existing fingerprints...")
                    existing = torch.load(fingerprint_path, map_location=device)
                    if existing.dim() == 1:
                        existing = existing.unsqueeze(0)
                    fingerprints = torch.cat([existing, fingerprints], dim=0)
                else:
                    print("[DEBUG] No existing fingerprints found. Creating new file...")

                torch.save(fingerprints.cpu(), fingerprint_path)
                print(f"Appended Face Fingerprint(s). Total enrolled: {fingerprints.size(0)}")
                break
        elif key == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()


def run_inference(mtcnn, resnet_jit, device, fingerprint_path):
    if not os.path.exists(fingerprint_path):
        print("\n[ERROR] No fingerprints enrolled. Please enroll first.")
        return

    # Load fingerprint (already L2 Normalized from enrollment phase)
    stored_fingerprints = torch.load(fingerprint_path, map_location=device)
    if stored_fingerprints.dim() == 1:
        stored_fingerprints = stored_fingerprints.unsqueeze(0)

    print("\n--- REAL-TIME INFERENCE PHASE ---")
    print("Press 'Q' to return to menu.")
    cap = cv2.VideoCapture(0)
    frame_count = 0
    
    # State tracking locks
    verified_counts = defaultdict(int)
    prev_sims = {}
    alert_frames = 0
    last_frame = None
    
    # Adaptive Threshold & Smoothing Configuration
    BASE_THRESHOLD = 0.60
    smoothed_sims = {}
    adaptive_thresholds = defaultdict(lambda: BASE_THRESHOLD)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
            
        frame_count += 1
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
            
        if frame_count % 2 != 0:
            if last_frame is not None:
                cv2.imshow('Security Pipeline', last_frame)
            continue

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, probs = mtcnn.detect(img_rgb)
        display_frame = frame.copy()
        fh, fw, _ = frame.shape
        
        if boxes is not None:
            faces = mtcnn(img_rgb)
            
            spoof_flags = []
            for box in boxes:
                x1, y1, x2, y2 = map(int, box)
                cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(fw, x2), min(fh, y2)
                face_crop = frame[cy1:cy2, cx1:cx2]
                spoof_flags.append(is_spoof(face_crop))

            if faces is not None:
                faces = faces.to(device)

                with torch.no_grad():
                    live_embeddings = resnet_jit(faces)
                    live_embeddings = F.normalize(live_embeddings, p=2, dim=1)
                
                # Compute Cosine Similarity Matrix: shape (num_live_faces, num_stored_fingerprints)
                similarities = torch.mm(live_embeddings, stored_fingerprints.t())
                max_sims, max_indices = torch.max(similarities, dim=1)
                
                # Check anomaly injection on primary face dynamically
                primary_id = max_indices[0].item()
                primary_sim = max_sims[0].item()
                if primary_id in prev_sims:
                    delta_sim = abs(prev_sims[primary_id] - primary_sim)
                    # If similarity crashes suddenly across adjacent frames natively = inject / spoof alert
                    if delta_sim > 0.35:
                        alert_frames = 15
                prev_sims[primary_id] = primary_sim
                
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = map(int, box)
                    raw_sim = max_sims[i].item()
                    prob = probs[i] if probs is not None else 1.0
                    matched_id = max_indices[i].item()
                    is_spoofed = spoof_flags[i]
                    
                    # 1. Temporal Smoothing (EMA stabilization across frames)
                    if matched_id in smoothed_sims:
                        sim = 0.3 * raw_sim + 0.7 * smoothed_sims[matched_id]
                    else:
                        sim = raw_sim
                    smoothed_sims[matched_id] = sim
                    
                    # 2. Get dynamic threshold for this ID
                    current_thresh = adaptive_thresholds[matched_id]
                    
                    if is_spoofed:
                        verified_counts[matched_id] = 0
                        ident_status = "SPOOF DETECTED"
                        status_color = (0, 0, 255)
                    else:
                        # 3-Frame Stateful Verification Protocol
                        if sim >= current_thresh:
                            verified_counts[matched_id] += 1
                            # 3. Adaptive Thresholding (adjust dynamic threshold based on confident matches)
                            # Keep a safety buffer below the actual similarity for flexibility
                            target_thresh = max(BASE_THRESHOLD, sim - 0.08)
                            adaptive_thresholds[matched_id] = 0.9 * current_thresh + 0.1 * target_thresh
                        else:
                            verified_counts[matched_id] = 0
                            
                        is_verified = (verified_counts[matched_id] >= 3)
                        ident_status = f"VERIFIED ID-{matched_id}" if is_verified else "UNKNOWN"
                        status_color = (0, 255, 0) if is_verified else (0, 165, 255)
                    
                    # HUD Overlay
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), status_color, 2)
                    cv2.putText(display_frame, f"ID: {ident_status}", (x1, y1 - 30 if y1 > 50 else y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
                    
                    if not is_spoofed:
                        cv2.putText(display_frame, f"Cosine Sim: {sim:.3f}", (x1, y1 - 10 if y1 > 50 else y1 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        cv2.putText(display_frame, f"Thresh: {current_thresh:.3f}", (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                        if not is_verified and ident_status == "UNKNOWN":
                            if prob < 0.995 or (0.50 < sim < current_thresh):
                                cv2.putText(display_frame, "Please remove specs/mask", (x1, y2 + 40 if y2 < display_frame.shape[0]-40 else y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        
        if alert_frames > 0:
            cv2.putText(display_frame, "[SPOOF/ANOMALY DETECTED]", (display_frame.shape[1]//2 - 200, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            alert_frames -= 1
            
        last_frame = display_frame
        cv2.imshow('Security Pipeline', display_frame)

    cap.release()
    cv2.destroyAllWindows()


def main():
    print("Compiling Biometric Security Pipeline Models to JIT (this might take a few seconds)...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mtcnn = MTCNN(keep_all=True, post_process=True, device=device)
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

    # JIT Compilation trace to override Python interpreting to C++ execution layers
    dummy_input = torch.randn(1, 3, 160, 160).to(device)
    with torch.no_grad():
        resnet_jit = torch.jit.trace(resnet, dummy_input)

    fingerprint_path = 'fingerprint.pt'

    if os.path.exists(fingerprint_path):
        print("Note: If existing fingerprints were captured before FaceID-Precision update, please DELETE fingerprint.pt and re-enroll them!")

    while True:
        print("\n" + "="*40)
        print("  BIOMETRIC PIPELINE MENU")
        print("="*40)
        print("1. Enroll Face(s)")
        print("2. Start Inference")
        print("3. Exit")
        print("="*40)
        
        choice = input("Enter choice (1/2/3): ").strip()
        
        if choice == '1':
            enroll(mtcnn, resnet_jit, device, fingerprint_path)
        elif choice == '2':
            run_inference(mtcnn, resnet_jit, device, fingerprint_path)
        elif choice == '3':
            print("Exiting pipeline. Goodbye!")
            break
        else:
            print("Invalid choice. Please select 1, 2, or 3.")

if __name__ == '__main__':
    main()