import cv2
import time
import math
import numpy as np
import mediapipe as mp

# ============================================================
# SETTINGS
# ============================================================

# -- Neck flexion thresholds (degrees added from baseline)
FLEX_WARN_DEG   = 20.0   # bend > 20 deg -> WARN
FLEX_DANGER_DEG = 30.0   # bend > 30 deg -> DANGER

# -- Alert
ALERT_AFTER_SEC   = 2.0    # seconds of DANGER before alert
BEEP_COOLDOWN_SEC = 1.0
VIS_THRESHOLD     = 0.5    # minimum landmark visibility (Pose)
FACE_VIS_THRESHOLD = 0.6   # Face Mesh minimum confidence

# -- Calibration
CALIB_FRAMES = 90          # ~3 sec at 30fps

# -- Adaptive Baseline (slowly adjusts baseline when SAFE)
ADAPT_RATE = 0.0005        # smaller = slower change

# -- Sitting time
WORK_LIMIT_MIN    = 45
BREAK_SUGGEST_MIN = 5
BREAK_SUGGEST_MAX = 10

# -- Camera
CAMERA_INDEX    = 0
CAPTURE_BACKEND = "MSMF"   # change to "AUTO" if camera not detected
FRAME_W = 1280
FRAME_H = 720

# -- Smoothing (Exponential Moving Average)
EMA_ALPHA = 0.25           # 0=very smooth, 1=no smoothing

# ============================================================
# Face Mesh landmark indices
# ============================================================
# 10  = forehead (center of forehead)
# 152 = chin     (chin tip)
# 168 = nose bridge -> used to detect forward head
# 1   = nose tip
FOREHEAD_IDX  = 10
CHIN_IDX      = 152
NOSE_BRIDGE   = 168
NOSE_TIP      = 1

# ============================================================
# UTILITIES
# ============================================================

def angle_2d(p1, p2, ref="vertical"):
    """
    Compute angle (degrees) of vector p1->p2
    ref="vertical"   -> compare to vertical axis (0 deg = straight up)
    ref="horizontal" -> compare to horizontal axis (0 deg = flat)
    Returns 0-90
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    if ref == "vertical":
        ang = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
    else:
        ang = math.degrees(math.atan2(abs(dy), abs(dx) + 1e-6))
    return ang

def vector_angle(v1, v2):
    """
    Angle between two vectors (degrees) using dot product.
    Supports 2D and 3D.
    """
    v1 = np.array(v1, dtype=float)
    v2 = np.array(v2, dtype=float)
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return math.degrees(math.acos(np.clip(cos_a, -1.0, 1.0)))

def ema(prev, new, alpha=EMA_ALPHA):
    """Exponential Moving Average for smoothing angle values"""
    if prev is None:
        return new
    return alpha * new + (1 - alpha) * prev

def safe_get_landmark_pose(landmarks, idx, w, h):
    lm = landmarks[idx]
    return (int(lm.x * w), int(lm.y * h), float(lm.visibility))

def get_face_point(face_landmarks, idx, w, h):
    """Get (x, y) from Face Mesh landmark"""
    lm = face_landmarks.landmark[idx]
    return (int(lm.x * w), int(lm.y * h))

def get_best_shoulder_ear(lm, w, h):
    """
    Select the side (shoulder+ear) with better visibility.
    Left: shoulder=11, ear=7 | Right: shoulder=12, ear=8
    Returns ((p_shoulder, p_ear), side) or (None, None)
    """
    pairs = [(11, 7, "L"), (12, 8, "R")]
    best, best_vis, best_side = None, -1, None
    for sh_idx, ear_idx, side in pairs:
        sh  = safe_get_landmark_pose(lm, sh_idx, w, h)
        ear = safe_get_landmark_pose(lm, ear_idx, w, h)
        if sh[2] >= VIS_THRESHOLD and ear[2] >= VIS_THRESHOLD:
            avg = (sh[2] + ear[2]) / 2
            if avg > best_vis:
                best_vis  = avg
                best      = ((sh[0], sh[1]), (ear[0], ear[1]))
                best_side = side
    return best, best_side

def compute_neck_angle(face_lm, pose_lm, w, h):
    """
    Compute neck flexion angle using Face Mesh + Pose together.

    Method:
    1. HEAD AXIS  = forehead(10) -> chin(152)  [from Face Mesh]
       Shows the actual direction the head is facing.
    2. BODY AXIS  = midpoint shoulder -> ear   [from Pose]
       Shows the neck/body axis.
    3. neck_flexion = angle between the two axes

    Using both sources reduces error from 2D projection.
    """
    result = {
        "neck_flexion": None,   # neck bend angle (degrees)
        "fhp_offset": None,     # Forward Head Posture (pixels)
        "head_axis": None,      # (p_top, p_bottom) for drawing
        "body_axis": None,      # (p_shoulder, p_ear)
        "side": None,
        "source": "none"
    }

    # ---- Body axis from Pose ----
    pose_pair, side = get_best_shoulder_ear(pose_lm, w, h)
    if pose_pair is None:
        return result
    p_shoulder, p_ear = pose_pair
    result["body_axis"] = (p_shoulder, p_ear)
    result["side"] = side

    # ---- Head axis from Face Mesh ----
    if face_lm is not None:
        p_forehead = get_face_point(face_lm, FOREHEAD_IDX, w, h)
        p_chin     = get_face_point(face_lm, CHIN_IDX, w, h)
        p_nose_b   = get_face_point(face_lm, NOSE_BRIDGE, w, h)
        p_nose_t   = get_face_point(face_lm, NOSE_TIP, w, h)

        # head axis vector (forehead -> chin)
        head_vec = (p_chin[0] - p_forehead[0],
                    p_chin[1] - p_forehead[1])
        # body axis vector (shoulder -> ear)
        body_vec = (p_ear[0] - p_shoulder[0],
                    p_ear[1] - p_shoulder[1])

        # angle between head axis and body axis
        neck_flexion = vector_angle(head_vec, body_vec)

        # Forward Head Posture: is nose bridge further forward than ear?
        fhp = p_nose_b[0] - p_ear[0]   # positive = head forward (after mirror flip)

        result.update({
            "neck_flexion": neck_flexion,
            "fhp_offset": abs(fhp),
            "head_axis": (p_forehead, p_chin),
            "source": "pose+facemesh"
        })

    else:
        # Fallback: use Pose only (shoulder->ear vs vertical)
        body_vec = (p_ear[0] - p_shoulder[0],
                    p_ear[1] - p_shoulder[1])
        vertical = (0, -1)
        neck_flexion = vector_angle(body_vec, vertical)
        result.update({
            "neck_flexion": neck_flexion,
            "fhp_offset": None,
            "source": "pose_only"
        })

    return result

def beep():
    try:
        import winsound
        winsound.Beep(1200, 180)
    except Exception:
        print("\a", end="", flush=True)

def mmss(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds//60:02d}:{seconds%60:02d}"

def put_label(img, text, xy, scale=0.7, thickness=2, color=(0, 0, 0)):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)

def draw_guide_box(frame, w, h, landmark_ok=False):
    """Draw guide box to help user position the camera"""
    color = (0, 255, 0) if landmark_ok else (0, 200, 255)

    # Face box
    fx1, fx2 = w//2 - 90,  w//2 + 90
    fy1, fy2 = int(h*0.15), int(h*0.48)
    cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), color, 2)
    put_label(frame, "Face", (fx1+6, fy1+22), scale=0.6, color=color)

    # Shoulder box
    sx1, sx2 = w//2 - 240, w//2 + 240
    sy1, sy2 = int(h*0.48), int(h*0.82)
    cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), color, 2)
    put_label(frame, "Both Shoulders", (sx1+6, sy1+22), scale=0.6, color=color)

    # Center line
    cv2.line(frame, (w//2, 0), (w//2, h), color, 1)

# ============================================================
# MEDIAPIPE SETUP
# ============================================================

mp_pose      = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh
mp_draw      = mp.solutions.drawing_utils
mp_draw_styles = mp.solutions.drawing_styles

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,          # changed from 2->1 for better performance
    enable_segmentation=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,       # enable iris refinement for better accuracy
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_MSMF
                       if CAPTURE_BACKEND.upper() == "MSMF"
                       else cv2.CAP_ANY)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera. Try changing CAPTURE_BACKEND or CAMERA_INDEX.")

# ============================================================
# STATE MACHINE
#
# SETUP -> CALIBRATE -> RUNNING
# ============================================================

APP_STATE = "SETUP"

# SETUP
setup_ok_frames   = 0
SETUP_NEED_FRAMES = 45   # ~1.5 sec

# CALIBRATE
calib_angles   = []
baseline_angle = None
calib_started  = False

# RUNNING
risk_start_time   = None
last_beep_time    = 0.0
sit_session_start = None
break_mode        = False
break_start_time  = None

# Smoothing
smooth_flexion = None   # EMA of neck_flexion

print("=" * 60)
print("  Smart Ergonomics AI -- Pose + Face Mesh Edition")
print("  q=quit  |  b=break  |  r=recalibrate  |  c=start calibrate")
print("=" * 60)

# ============================================================
# MAIN LOOP
# ============================================================

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False

    # ---- Process both models ----
    pose_res      = pose.process(rgb)
    face_mesh_res = face_mesh.process(rgb)

    rgb.flags.writeable = True
    now = time.time()

    # ---- Extract landmarks ----
    pose_lm      = pose_res.pose_landmarks.landmark      if pose_res.pose_landmarks      else None
    face_lm_obj  = face_mesh_res.multi_face_landmarks[0] if face_mesh_res.multi_face_landmarks else None

    # ---- Draw skeleton ----
    if pose_res.pose_landmarks:
        mp_draw.draw_landmarks(
            frame, pose_res.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            mp_draw.DrawingSpec(color=(80,80,255), thickness=2, circle_radius=2),
            mp_draw.DrawingSpec(color=(80,80,255), thickness=2)
        )
    if face_lm_obj:
        mp_draw.draw_landmarks(
            frame, face_lm_obj,
            mp_face_mesh.FACEMESH_CONTOURS,
            mp_draw.DrawingSpec(color=(0,200,150), thickness=1, circle_radius=1),
            mp_draw.DrawingSpec(color=(0,200,150), thickness=1)
        )

    # ---- Compute angle ----
    angle_data = {"neck_flexion": None, "fhp_offset": None,
                  "head_axis": None, "body_axis": None,
                  "side": None, "source": "none"}
    if pose_lm is not None:
        angle_data = compute_neck_angle(face_lm_obj, pose_lm, w, h)

    # Smooth with EMA
    if angle_data["neck_flexion"] is not None:
        smooth_flexion = ema(smooth_flexion, angle_data["neck_flexion"])
    neck_flexion = smooth_flexion

    # Draw head axis (red line) and body axis (white line)
    if angle_data["head_axis"] is not None:
        p_top, p_bot = angle_data["head_axis"]
        cv2.line(frame, p_top, p_bot, (0, 0, 0), 6)
        cv2.line(frame, p_top, p_bot, (0, 100, 255), 2)   # red = head axis
    if angle_data["body_axis"] is not None:
        p_sh, p_ear = angle_data["body_axis"]
        cv2.line(frame, p_sh, p_ear, (0, 0, 0), 6)
        cv2.line(frame, p_sh, p_ear, (255, 255, 255), 2)  # white = body axis
        if neck_flexion is not None:
            cv2.putText(frame, f"{neck_flexion:.1f}deg",
                        (p_ear[0]+10, p_ear[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # ==========================================================
    # STATE: SETUP
    # ==========================================================
    if APP_STATE == "SETUP":
        # Check if landmarks are inside guide boxes
        in_pos = False
        if angle_data["body_axis"] is not None and angle_data["head_axis"] is not None:
            p_sh, p_ear   = angle_data["body_axis"]
            p_top, p_bot  = angle_data["head_axis"]
            fx1, fx2 = w//2-90,  w//2+90
            fy1, fy2 = int(h*0.06), int(h*0.40)
            sx1, sx2 = w//2-240, w//2+240
            sy1, sy2 = int(h*0.40), int(h*0.75)
            face_ok = fx1 < p_top[0] < fx2 and fy1 < p_top[1] < fy2
            sh_ok   = sx1 < p_sh[0]  < sx2 and sy1 < p_sh[1]  < sy2
            in_pos  = face_ok and sh_ok

        setup_ok_frames = setup_ok_frames + 1 if in_pos else 0
        draw_guide_box(frame, w, h, landmark_ok=in_pos)

        # Progress bar
        prog  = min(setup_ok_frames / SETUP_NEED_FRAMES, 1.0)
        bar_w = int((w - 60) * prog)
        cv2.rectangle(frame, (30, h-60), (w-30, h-35), (50, 50, 50), -1)
        cv2.rectangle(frame, (30, h-60), (30+bar_w, h-35),
                      (0, 255, 0) if prog < 1 else (0, 200, 255), -1)

        cv2.rectangle(frame, (0, 0), (w, 100), (40, 40, 40), -1)
        put_label(frame, "STEP 1 -- Position Camera", (15, 38),
                  scale=0.9, color=(255, 255, 255))
        msg = "Good position! Verifying..." if in_pos else "Align face and shoulders within the boxes"
        put_label(frame, msg, (15, 75), scale=0.7,
                  color=(0, 255, 0) if in_pos else (0, 200, 255))
        put_label(frame, f"Progress: {int(prog*100)}%",
                  (15, h-65), scale=0.65)

        if setup_ok_frames >= SETUP_NEED_FRAMES:
            APP_STATE = "CALIBRATE"
            print("[SETUP] OK: Good position -> entering CALIBRATE")

    # ==========================================================
    # STATE: CALIBRATE
    # ==========================================================
    elif APP_STATE == "CALIBRATE":
        cv2.rectangle(frame, (0, 0), (w, 100), (0, 100, 180), -1)
        put_label(frame, "STEP 2 -- Calibration: Your Sitting Posture",
                  (15, 38), scale=0.9, color=(255, 255, 255))

        if not calib_started:
            put_label(frame,
                      "Sit upright in your normal posture, then press 'c' to start baseline capture",
                      (15, 75), scale=0.65)
        else:
            prog  = min(len(calib_angles) / CALIB_FRAMES, 1.0)
            bar_w = int((w - 60) * prog)
            cv2.rectangle(frame, (30, h-60), (w-30, h-35), (50,50,50), -1)
            cv2.rectangle(frame, (30, h-60), (30+bar_w, h-35),
                          (0, 200, 255), -1)
            put_label(frame,
                      f"Capturing... {len(calib_angles)}/{CALIB_FRAMES}  -- Sit still and straight",
                      (15, 75), scale=0.68, color=(0, 255, 255))

            if neck_flexion is not None:
                calib_angles.append(neck_flexion)

            if len(calib_angles) >= CALIB_FRAMES:
                baseline_angle = float(np.mean(calib_angles))
                smooth_flexion = baseline_angle
                APP_STATE      = "RUNNING"
                print(f"[CALIBRATE] OK: baseline = {baseline_angle:.1f} deg")
                print(f"  WARN   > baseline + {FLEX_WARN_DEG} deg = {baseline_angle+FLEX_WARN_DEG:.1f} deg")
                print(f"  DANGER > baseline + {FLEX_DANGER_DEG} deg = {baseline_angle+FLEX_DANGER_DEG:.1f} deg")

    # ==========================================================
    # STATE: RUNNING
    # ==========================================================
    elif APP_STATE == "RUNNING":

        # ---- Determine risk level ----
        # delta = increase from baseline (positive = more bend)
        level = "NO_PERSON"
        delta = None
        fhp_warn = False   # initialize here to avoid NameError

        if neck_flexion is not None and baseline_angle is not None:
            delta = neck_flexion - baseline_angle
            if delta < FLEX_WARN_DEG:
                level = "SAFE"
            elif delta < FLEX_DANGER_DEG:
                level = "WARN"
            else:
                level = "DANGER"
        elif pose_lm is not None:
            level = "LOW_VIS"

        # ---- Forward Head Posture warning ----
        fhp = angle_data.get("fhp_offset")
        fhp_warn = (fhp is not None and fhp > 50 and level == "SAFE")
        if fhp_warn:
            level = "WARN"   # forward neck even without bending -> WARN

        # ---- Adaptive Baseline ----
        if level == "SAFE" and baseline_angle is not None and neck_flexion is not None:
            baseline_angle = (1 - ADAPT_RATE) * baseline_angle + ADAPT_RATE * neck_flexion

        # ---- Sitting timer ----
        person_present = level in ("SAFE", "WARN", "DANGER", "LOW_VIS")
        if person_present and not break_mode:
            if sit_session_start is None:
                sit_session_start = now

        sit_elapsed = 0 if sit_session_start is None else (now - sit_session_start)
        need_break  = (sit_session_start is not None) and \
                      (sit_elapsed / 60.0 >= WORK_LIMIT_MIN)

        break_elapsed = 0
        if break_mode and break_start_time is not None:
            break_elapsed = now - break_start_time

        # ---- Neck alert ----
        if level == "DANGER":
            if risk_start_time is None:
                risk_start_time = now
            if (now - risk_start_time) >= ALERT_AFTER_SEC:
                if (now - last_beep_time) >= BEEP_COOLDOWN_SEC:
                    beep()
                    last_beep_time = now
        else:
            risk_start_time = None

        # ---- Overlay UI ----
        bar_color = {"SAFE":   (0, 200, 0),
                     "WARN":   (0, 200, 255),
                     "DANGER": (0, 0, 255)}.get(level, (180, 180, 180))
        cv2.rectangle(frame, (0, 0), (w, 95), bar_color, -1)

        level_th = {"SAFE": "SAFE [OK]", "WARN": "WARNING [!]",
                    "DANGER": "DANGER [!!]"}.get(level, level)
        put_label(frame, f"Status: {level_th}", (15, 38), scale=0.95)

        # Show angle and source
        src_label = {"pose+facemesh": "Pose+FaceMesh [OK]",
                     "pose_only":     "Pose only (FaceMesh not found)"
                     }.get(angle_data["source"], "--")
        if neck_flexion is not None and baseline_angle is not None and delta is not None:
            d_str = f"+{delta:.1f}" if delta >= 0 else f"{delta:.1f}"
            fhp_str = f"  |  FHP: {fhp:.0f}px" if fhp is not None else ""
            put_label(frame,
                      f"Bend from baseline: {d_str} deg  "
                      f"[baseline={baseline_angle:.1f}  raw={neck_flexion:.1f}]"
                      f"{fhp_str}  -- {src_label}",
                      (15, 78), scale=0.58)
        else:
            put_label(frame, "No reliable landmark detected", (15, 78))

        # Sitting timer
        y_sit = 125
        if sit_session_start is None:
            put_label(frame, f"Sitting: --:--  /  {WORK_LIMIT_MIN:02d}:00",
                      (15, y_sit), scale=0.72)
        else:
            remain = max(0, WORK_LIMIT_MIN * 60 - sit_elapsed)
            put_label(frame,
                      f"Sitting: {mmss(sit_elapsed)}  /  {WORK_LIMIT_MIN:02d}:00  "
                      f"(Remaining: {mmss(remain)})",
                      (15, y_sit), scale=0.72)

        # Break reminder
        if need_break and not break_mode:
            cv2.rectangle(frame, (0, 145), (w, 195), (0, 140, 255), -1)
            put_label(frame,
                      f"Time for a break! Suggested: {BREAK_SUGGEST_MIN}-{BREAK_SUGGEST_MAX} min  |  Press 'b'",
                      (15, 178), scale=0.72)
        if break_mode:
            cv2.rectangle(frame, (0, 145), (w, 195), (200, 100, 0), -1)
            put_label(frame,
                      f"On break: {mmss(break_elapsed)}  |  "
                      f"Target: {BREAK_SUGGEST_MIN}-{BREAK_SUGGEST_MAX} min  |  Press 'b' to resume",
                      (15, 178), scale=0.72)

        # FHP warning banner
        if fhp_warn:
            cv2.rectangle(frame, (0, 200), (w, 240), (0, 80, 200), -1)
            put_label(frame, "!  Forward Head Posture detected -- Pull your neck back!",
                      (15, 228), scale=0.72)

        put_label(frame, "q=quit  |  b=break  |  r=recalibrate",
                  (15, h-15), scale=0.6)
        put_label(frame,
                  "Pose(complexity=1) + FaceMesh(refine) | Personal baseline + Adaptive",
                  (w-660, h-15), scale=0.50)

    # ============================================================
    cv2.imshow("Smart Ergonomics AI -- Pose + Face Mesh", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('b') and APP_STATE == "RUNNING":
        if not break_mode:
            break_mode, break_start_time = True, now
        else:
            break_mode        = False
            break_start_time  = None
            sit_session_start = now
    if key == ord('c') and APP_STATE == "CALIBRATE":
        calib_started = True
        calib_angles  = []
        smooth_flexion = None
    if key == ord('r'):
        APP_STATE      = "CALIBRATE"
        calib_started  = False
        calib_angles   = []
        baseline_angle = None
        smooth_flexion = None
        sit_session_start = None
        print("[INFO] Reset calibration")

# ============================================================
# CLEANUP
# ============================================================
cap.release()
cv2.destroyAllWindows()
pose.close()
face_mesh.close()