# main.py
# FastAPI backend for liveness detection with replay/loop detection

import asyncio
import base64
import logging
import time
import random
from typing import List

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

# --- Basic Setup ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- MediaPipe Initialization ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# --- Landmark Indices for EAR and MAR ---
# Right eye landmarks from MediaPipe
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
# Left eye landmarks from MediaPipe
LEFT_EYE = [362, 382, 381, 380, 374, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398, 463]
# Mouth landmarks for MAR calculation
MOUTH = [61, 291, 39, 269]

# --- Liveness Check State Machine ---
CHALLENGES_MASTER = [
    {"direction": "up-right", "instruction": "Look at the dot in the TOP-RIGHT corner"},
    {"direction": "up-left", "instruction": "Look at the dot in the TOP-LEFT corner"},
    {"direction": "down-right", "instruction": "Look at the dot in the BOTTOM-RIGHT corner"},
    {"direction": "down-left", "instruction": "Look at the dot in the BOTTOM-LEFT corner"},
    {"direction": "left", "instruction": "Look to your LEFT"},
    {"direction": "right", "instruction": "Look to your RIGHT"},
    {"direction": "up", "instruction": "Look UP"},
    {"direction": "down", "instruction": "Look DOWN"},
    {"direction": "smile", "instruction": "Please SMILE"}
]
# Configurable flag
RANDOMIZE_ORDER = True

CHALLENGE_WINDOW_SECONDS = 4
MAX_ATTEMPTS_PER_CHALLENGE = 3
MAX_TOTAL_FAILURES = 5


def is_static_or_loop(frame1, frame2, threshold=0.98):
    """
    Detect if two consecutive frames are almost identical.
    If similarity > threshold, it's likely a replayed or looped video.
    """
    diff = cv2.absdiff(frame1, frame2)
    non_zero = np.count_nonzero(diff)
    total = diff.size
    similarity = 1 - (non_zero / total)
    return similarity > threshold

# Helper function to calculate Euclidean distance
def euclidean_distance(p1, p2):
    return ((p2.x - p1.x)**2 + (p2.y - p1.y)**2)**0.5

# Helper function to calculate Eye Aspect Ratio (EAR)
def get_ear(landmarks, eye_indices):
    try:
        # vertical landmarks
        p2 = landmarks.landmark[eye_indices[1]]
        p6 = landmarks.landmark[eye_indices[5]]
        p3 = landmarks.landmark[eye_indices[2]]
        p5 = landmarks.landmark[eye_indices[4]]
        # horizontal landmark
        p1 = landmarks.landmark[eye_indices[0]]
        p4 = landmarks.landmark[eye_indices[3]]

        v1 = euclidean_distance(p2, p6)
        v2 = euclidean_distance(p3, p5)
        h = euclidean_distance(p1, p4)
        
        # Avoid division by zero
        if h == 0:
            return 0.0
        ear = (v1 + v2) / (2.0 * h)
        return ear
    except IndexError:
        return 0.0

# Helper function to calculate Mouth Aspect Ratio (MAR)
def get_mar(landmarks, mouth_indices):
    try:
        # vertical landmarks
        p2 = landmarks.landmark[mouth_indices[1]]
        p4 = landmarks.landmark[mouth_indices[3]]
        # horizontal landmarks
        p1 = landmarks.landmark[mouth_indices[0]]
        p3 = landmarks.landmark[mouth_indices[2]]
        
        v = euclidean_distance(p2, p4)
        h = euclidean_distance(p1, p3)
        
        if h == 0:
            return 0.0
        mar = v / h
        return mar
    except IndexError:
        return 0.0

def get_gaze_direction(landmarks, frame_width, frame_height):
    if not landmarks: return "center"
    
    # Use nose tip for horizontal gaze
    nose_tip = landmarks.landmark[1]
    
    # Use center of the face for vertical gaze
    center_of_face = landmarks.landmark[168]
    
    horizontal_direction = ""
    # Check horizontal position
    if nose_tip.x < 0.4: horizontal_direction = "up-right"
    elif nose_tip.x > 0.6: horizontal_direction = "up-left"
    else: horizontal_direction = "center-horizontal"

    vertical_direction = ""
    # Check vertical position
    if center_of_face.y < 0.4: vertical_direction = "up"
    elif center_of_face.y > 0.6: vertical_direction = "down"
    else: vertical_direction = "center-vertical"

    if horizontal_direction == "up-right" and vertical_direction == "up":
        return "up-right"
    elif horizontal_direction == "up-left" and vertical_direction == "up":
        return "up-left"
    elif horizontal_direction == "up-right" and vertical_direction == "down":
        return "down-right"
    elif horizontal_direction == "up-left" and vertical_direction == "down":
        return "down-left"
    else:
        return "center"


class LivenessManager:
    """Manages the state of the liveness check for a single WebSocket connection."""

    def __init__(self, websocket: WebSocket):
        self.websocket = websocket
        # Select 4 random challenges from the master list
        
        # Select 4 challenges (excluding "smile" which should be the final challenge).
        # We need to make sure we have at least 4 challenges to pick from before smile.
        temp_challenges = [c for c in CHALLENGES_MASTER if c["direction"] != "smile"]
        if len(temp_challenges) < 4:
            raise ValueError("Not enough challenges to select 4 random ones.")
        
        random_challenges = random.sample(temp_challenges, 4)
        
        # Interleave the center challenge between the random challenges
        self.challenges = []
        for challenge in random_challenges:
            self.challenges.append({"direction": "center", "instruction": "Please center your face"})
            self.challenges.append(challenge)
        
        # Add the final smile challenge
        self.challenges.append({"direction": "center", "instruction": "Please center your face"})
        self.challenges.append({"direction": "smile", "instruction": "Please SMILE"})
        
        self.challenge_index = 0
        self.attempts = 0
        self.total_failures = 0
        self.liveness_passed = False
        self.last_frame = None  # for replay detection
        self.blink_state = "open"
        self.smile_detected = False

    async def run_check(self):
        """Runs the full challenge sequence with a global timeout."""
        LIVENESS_TIMEOUT_SECONDS = 25.0  # Time limit for the entire process

        try:
            await asyncio.wait_for(self._run_challenges_loop(), timeout=LIVENESS_TIMEOUT_SECONDS)
            self.liveness_passed = True
            await self.send_final_result(True)
        except asyncio.TimeoutError:
            logger.warning("Liveness check timed out.")
            await self.send_final_result(False, "Time limit exceeded. Please try again.")
        except WebSocketDisconnect:
            logger.info("Client disconnected.")
        except Exception as e:
            logger.error(f"Error during liveness check: {e}")
            await self.send_final_result(False, "Internal error.")

    async def _run_challenges_loop(self):
        """Private helper to run the challenges, allowing the main function to handle the timeout."""
        while self.challenge_index < len(self.challenges):
            current_challenge = self.challenges[self.challenge_index]
            is_challenge_passed = await self.handle_single_challenge(current_challenge)
            if is_challenge_passed:
                self.challenge_index += 1
            else:
                await self.send_final_result(False, "You failed to complete a step in time or spoofing detected.")
                return

    async def handle_single_challenge(self, challenge):
        """Manages attempts for one challenge"""
        await self.send_challenge(challenge)
        self.attempts = 0

        while self.attempts < MAX_ATTEMPTS_PER_CHALLENGE:
            await asyncio.sleep(1.5)  # brief pause before attempt
            attempt_succeeded = await self.run_attempt_window(challenge)

            if attempt_succeeded:
                await self.send_feedback(True, "Great! Moving to the next step.")
                return True

            self.attempts += 1
            remaining = MAX_ATTEMPTS_PER_CHALLENGE - self.attempts
            if remaining > 0:
                await self.send_feedback(False, f"Let's try that again. {remaining} attempts left.")
            else:
                logger.warning(f"Failed all attempts for {challenge['direction']}")

        return False

    async def run_attempt_window(self, challenge):
        """Waits for user response during challenge window"""
        start_time = time.time()
        direction = challenge["direction"]
        while time.time() - start_time < CHALLENGE_WINDOW_SECONDS:
            try:
                frame_data = await asyncio.wait_for(self.websocket.receive_text(), timeout=5.0)
                image = self.decode_frame(frame_data)
                
                # --- NEW: Replay detection check ---
                if self.last_frame is not None:
                    if is_static_or_loop(self.last_frame, image):
                        logger.warning("⚠️ Possible looped/replayed video detected!")
                        return False
                self.last_frame = image

                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(image_rgb)
                
                if results.multi_face_landmarks:
                    landmarks = results.multi_face_landmarks[0]

                    if direction in ["up-left", "up-right", "down-left", "down-right", "left", "right", "up", "down"]:
                        gaze_direction = self.get_gaze_direction(image)
                        if gaze_direction == direction:
                            logger.info(f"Succeeded: {direction}")
                            return True
                    
                    elif direction == "blink":
                        # blink check is removed as per request
                        pass
                    
                    elif direction == "smile":
                        mar = get_mar(landmarks, MOUTH)
                        if mar > 0.5:
                            logger.info("Succeeded: smile")
                            return True
                    
                    elif direction == "center":
                        gaze_direction = self.get_gaze_direction(image)
                        if gaze_direction == "center":
                            logger.info("Succeeded: center")
                            return True

            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Frame error: {e}")
                self.total_failures += 1
                if self.total_failures > MAX_TOTAL_FAILURES:
                    raise e
        return False


    async def send_challenge(self, challenge):
        await self.websocket.send_json(
            {"type": "instruction", "message": challenge["instruction"], "direction": challenge["direction"]}
        )

    def decode_frame(self, data: str) -> np.ndarray:
        header, encoded = data.split(",", 1)
        decoded_data = base64.b64decode(encoded)
        image = np.frombuffer(decoded_data, dtype=np.uint8)
        return cv2.imdecode(image, cv2.IMREAD_COLOR)

    def get_gaze_direction(self, image: np.ndarray) -> str:
        """Analyzes gaze direction"""
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(image_rgb)

        if not results.multi_face_landmarks:
            return "no-face"

        face_landmarks = results.multi_face_landmarks[0]
        landmarks = np.array([(lm.x, lm.y, lm.z) for lm in face_landmarks.landmark])

        # Iris & eye indices for gaze calculation
        left_eye_iris = landmarks[473:478]
        right_eye_iris = landmarks[468:473]
        left_eye_left_corner_idx, left_eye_right_corner_idx = 33, 133
        right_eye_left_corner_idx, right_eye_right_corner_idx = 362, 263
        left_eye_top_idx, left_eye_bottom_idx = 159, 145
        right_eye_top_idx, right_eye_bottom_idx = 386, 374

        left_iris_center = left_eye_iris.mean(axis=0)
        right_iris_center = right_eye_iris.mean(axis=0)

        # Horizontal gaze calculation
        left_eye_width = landmarks[left_eye_right_corner_idx][0] - landmarks[left_eye_left_corner_idx][0]
        left_gaze_ratio = (left_iris_center[0] - landmarks[left_eye_left_corner_idx][0]) / left_eye_width if left_eye_width != 0 else 0.5

        right_eye_width = landmarks[right_eye_right_corner_idx][0] - landmarks[right_eye_left_corner_idx][0]
        right_gaze_ratio = (right_iris_center[0] - landmarks[right_eye_left_corner_idx][0]) / right_eye_width if right_eye_width != 0 else 0.5

        avg_horizontal_ratio = (left_gaze_ratio + right_gaze_ratio) / 2.0

        # Vertical gaze calculation
        left_eye_height = landmarks[left_eye_bottom_idx][1] - landmarks[left_eye_top_idx][1]
        left_vertical_ratio = (left_iris_center[1] - landmarks[left_eye_top_idx][1]) / left_eye_height if left_eye_height != 0 else 0.5

        right_eye_height = landmarks[right_eye_bottom_idx][1] - landmarks[right_eye_top_idx][1]
        right_vertical_ratio = (right_iris_center[1] - landmarks[right_eye_top_idx][1]) / right_eye_height if right_eye_height != 0 else 0.5

        avg_vertical_ratio = (left_vertical_ratio + right_vertical_ratio) / 2.0
        
        # --- Adjusted Thresholds for more forgiving center detection ---
        horizontal_direction = ""
        # Widen the range to make it more forgiving
        if avg_horizontal_ratio < 0.40: horizontal_direction = "right"
        elif avg_horizontal_ratio > 0.60: horizontal_direction = "left"
    
        vertical_direction = ""
        # Widen the range to make it more forgiving
        if avg_vertical_ratio < 0.40: vertical_direction = "up"
        elif avg_vertical_ratio > 0.60: vertical_direction = "down"

        if vertical_direction and horizontal_direction:
            return f"{vertical_direction}-{horizontal_direction}"
        if vertical_direction:
            return vertical_direction
        if horizontal_direction:
            return horizontal_direction
        
        # For centering check, a slightly wider range is used for better user experience
        if 0.40 <= avg_horizontal_ratio <= 0.60 and 0.40 <= avg_vertical_ratio <= 0.60:
            return "center"

        return "no-face-center"

    async def send_feedback(self, success: bool, message: str):
        await self.websocket.send_json({"type": "feedback", "success": success, "message": message})

    async def send_final_result(self, success: bool, message: str = ""):
        final_message = "Liveness check successful!" if success else f"Liveness check failed: {message}"
        await self.websocket.send_json({"type": "final_result", "success": success, "message": final_message})


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    manager = LivenessManager(websocket)
    await manager.run_check()