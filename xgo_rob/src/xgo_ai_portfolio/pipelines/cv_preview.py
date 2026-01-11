from __future__ import annotations

import time
from typing import List, Literal, Optional

import numpy as np


DetectorName = Literal["face", "hands", "pose"]
DisplayName = Literal["window", "lcd"]


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "OpenCV is required for Demo A. Install with: pip install -e .[demo-a]"
        ) from exc
    return cv2


def _make_detector(detector: DetectorName):
    if detector == "face":
        from xgo_ai_portfolio.vision.mediapipe_face import MediaPipeFaceDetector

        return MediaPipeFaceDetector()
    if detector == "hands":
        from xgo_ai_portfolio.vision.mediapipe_hands import MediaPipeHandsDetector

        return MediaPipeHandsDetector()
    if detector == "pose":
        from xgo_ai_portfolio.vision.mediapipe_pose import MediaPipePoseDetector

        return MediaPipePoseDetector()
    raise ValueError(f"Unknown detector: {detector}")


# --------------------------------------------------------------------------
# Hand gesture recognition (from original hands.py)
# --------------------------------------------------------------------------


def finger_stretch_detect(
    point1: np.ndarray, point2: np.ndarray, point3: np.ndarray
) -> int:
    """
    Detects if a finger is stretched by comparing distances.

    Args:
        point1 (np.ndarray): Reference point (wrist or base).
        point2 (np.ndarray): Middle joint.
        point3 (np.ndarray): Fingertip.

    Returns:
        int: 1 if finger is stretched, 0 otherwise.
    """
    dist1 = np.linalg.norm(point2 - point1)
    dist2 = np.linalg.norm(point3 - point1)
    return 1 if dist2 > dist1 else 0


def detect_hands_gesture(result: List[int]) -> str:
    """
    Detects hand gesture from finger states.

    Args:
        result (List[int]): List of 5 values (0/1) for each finger.

    Returns:
        str: Gesture name.
    """
    if result == [1, 0, 0, 0, 0]:
        return "good"
    if result == [0, 1, 0, 0, 0]:
        return "one"
    if result == [0, 0, 1, 0, 0]:
        return "please civilization in testing"
    if result == [0, 1, 1, 0, 0]:
        return "two"
    if result == [0, 1, 1, 1, 0]:
        return "three"
    if result == [0, 1, 1, 1, 1]:
        return "four"
    if result == [1, 1, 1, 1, 1]:
        return "five"
    if result == [1, 0, 0, 0, 1]:
        return "six"
    if result == [0, 0, 1, 1, 1]:
        return "OK"
    if result == [0, 0, 0, 0, 0]:
        return "stone"
    return "not in detect range..."


GESTURE_ACTION_MAP_LITE = {
    "good": 23,
    "one": 7,
    "two": 8,
    "three": 9,
    "four": 22,
    "five": 1,
    "six": 24,
    "OK": 19,
    "stone": 20,
}

GESTURE_ACTION_MAP_RIDER = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
}


# --------------------------------------------------------------------------
# Pose angle calculation (from original pose.py)
# --------------------------------------------------------------------------


def calc_angles(a: List[float], b: List[float], c: List[float]) -> float:
    """
    Calculates the angle at point b formed by points a-b-c.

    Args:
        a (List[float]): First point [x, y, z].
        b (List[float]): Middle point (vertex).
        c (List[float]): Third point.

    Returns:
        float: Angle in degrees.
    """
    a_arr = np.array(a)
    b_arr = np.array(b)
    c_arr = np.array(c)

    radians = np.arctan2(c_arr[1] - b_arr[1], c_arr[0] - b_arr[0]) - np.arctan2(
        a_arr[1] - b_arr[1], a_arr[0] - b_arr[0]
    )
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180:
        angle = 360 - angle
    return float(angle)


def get_knee_angle(landmarks, mp_pose) -> List[float]:
    """
    Gets the knee angles from pose landmarks.

    Args:
        landmarks: MediaPipe pose landmarks.
        mp_pose: MediaPipe pose solutions module.

    Returns:
        List[float]: [right_angle, left_angle, mid_angle].
    """

    def get_lm(part_name: str) -> List[float]:
        lm = landmarks[mp_pose.PoseLandmark[part_name].value]
        return [lm.x, lm.y, lm.z]

    r_hip = get_lm("RIGHT_HIP")
    l_hip = get_lm("LEFT_HIP")
    r_knee = get_lm("RIGHT_KNEE")
    l_knee = get_lm("LEFT_KNEE")
    r_ankle = get_lm("RIGHT_ANKLE")
    l_ankle = get_lm("LEFT_ANKLE")

    r_angle = calc_angles(r_hip, r_knee, r_ankle)
    l_angle = calc_angles(l_hip, l_knee, l_ankle)

    m_hip = [(r_hip[i] + l_hip[i]) / 2 for i in range(3)]
    m_knee = [(r_knee[i] + l_knee[i]) / 2 for i in range(3)]
    m_ankle = [(r_ankle[i] + l_ankle[i]) / 2 for i in range(3)]
    mid_angle = calc_angles(m_hip, m_knee, m_ankle)

    return [r_angle, l_angle, mid_angle]


def get_body_ratio(landmarks, mp_pose) -> float:
    """
    Gets the body ratio (leg length / body length).

    Args:
        landmarks: MediaPipe pose landmarks.
        mp_pose: MediaPipe pose solutions module.

    Returns:
        float: Body ratio.
    """
    r_body = abs(
        landmarks[mp_pose.PoseLandmark["RIGHT_SHOULDER"].value].y
        - landmarks[mp_pose.PoseLandmark["RIGHT_HIP"].value].y
    )
    l_body = abs(
        landmarks[mp_pose.PoseLandmark["LEFT_SHOULDER"].value].y
        - landmarks[mp_pose.PoseLandmark["LEFT_HIP"].value].y
    )
    avg_body = (r_body + l_body) / 2

    r_leg = abs(
        landmarks[mp_pose.PoseLandmark["RIGHT_HIP"].value].y
        - landmarks[mp_pose.PoseLandmark["RIGHT_ANKLE"].value].y
    )
    l_leg = abs(
        landmarks[mp_pose.PoseLandmark["LEFT_HIP"].value].y
        - landmarks[mp_pose.PoseLandmark["LEFT_ANKLE"].value].y
    )
    return max(r_leg, l_leg) / avg_body if avg_body > 0 else 0


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------


def run_cv_preview(
    *,
    detector: DetectorName,
    camera_index: int,
    width: int,
    height: int,
    flip: bool,
    window_title: str,
    display: DisplayName = "window",
    max_frames: int = 0,
    robot_follow: bool = False,
    mock_robot: bool = True,
    robot_port: str = "/dev/ttyAMA0",
) -> int:
    """
    Runs Demo A: camera -> MediaPipe -> overlay -> display.

    With robot_follow=True, the robot will:
    - Face detection: track face position and adjust attitude (yaw/pitch)
    - Hands detection: recognize gestures and trigger robot actions
    - Pose detection: follow user's squat motion

    Args:
        detector (DetectorName): Which MediaPipe detector to run.
        camera_index (int): OpenCV camera index.
        width (int): Capture width.
        height (int): Capture height.
        flip (bool): Whether to flip the frame horizontally (selfie mode).
        window_title (str): OpenCV window title (window mode only).
        display (DisplayName): Output target: "window" or "lcd".
        max_frames (int): If > 0, exits after N frames (useful for smoke tests).
        robot_follow (bool): Enable robot following behavior.
        mock_robot (bool): Use mock robot instead of real hardware.
        robot_port (str): Robot serial port (for real robot).

    Returns:
        int: Process exit code (0 success).
    """
    cv2 = _require_cv2()

    from xgo_ai_portfolio.hardware.camera_opencv import OpenCVCamera
    from xgo_ai_portfolio.vision.overlay import draw_fps, draw_label

    mp_detector = _make_detector(detector)
    if display == "window":
        from xgo_ai_portfolio.hardware.mocks import WindowDisplay

        display_device = WindowDisplay(title=window_title)
    elif display == "lcd":
        from xgo_ai_portfolio.hardware.lcd_xgo import XGOLcdDisplay

        display_device = XGOLcdDisplay()
    else:
        raise ValueError(f"Unknown display: {display}")

    # Robot and button setup
    robot = None
    button = None
    if robot_follow:
        from xgo_ai_portfolio.hardware.robot_xgo import (
            MockXGORobot,
            RobotConfig,
            XGORobot,
        )
        from xgo_ai_portfolio.hardware.button import MockButton, XGOButton

        if mock_robot:
            robot = MockXGORobot()
            button = MockButton()
        else:
            robot = XGORobot(RobotConfig(port=robot_port))
            try:
                button = XGOButton()
            except ImportError:
                button = MockButton()

        robot.reset()

    # State variables for gesture detection
    dogtime = 0.0
    pose_height = 115

    last_t = time.perf_counter()
    fps = 0.0
    frames = 0

    try:
        with OpenCVCamera(index=camera_index, width=width, height=height) as cam:
            for frame in cam.frames():
                frames += 1
                frame_bgr = frame.bgr
                if flip:
                    frame_bgr = cv2.flip(frame_bgr, 1)

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                results = mp_detector.process(frame_rgb)
                mp_detector.draw(frame_bgr, results)

                # Robot following logic
                if robot is not None and robot_follow:
                    dog_type = robot.dog_type or "L"

                    if detector == "face":
                        # Face tracking: control robot attitude
                        _handle_face_tracking(results, frame_bgr, robot, dog_type)

                    elif detector == "hands":
                        # Hand gesture recognition
                        gesture, dogtime = _handle_hand_gesture(
                            results, frame_bgr, robot, dog_type, dogtime
                        )
                        if gesture:
                            draw_label(frame_bgr, f"Gesture: {gesture}", org=(10, 90))

                    elif detector == "pose":
                        # Pose following (squat)
                        pose_height = _handle_pose_following(
                            results, frame_bgr, robot, pose_height, mp_detector
                        )

                now = time.perf_counter()
                dt = now - last_t
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                last_t = now

                draw_fps(frame_bgr, fps)
                mode_str = "robot" if robot_follow else "preview"
                draw_label(frame_bgr, f"Detector: {detector} ({mode_str})", org=(10, 60))

                key = display_device.show(frame_bgr)

                # Check for exit
                if display == "window" and key in (27, ord("q")):
                    break
                if button is not None and button.press_b():
                    break
                if max_frames > 0 and frames >= max_frames:
                    break

    finally:
        display_device.close()
        if robot is not None:
            robot.reset()
            robot.close()

    return 0


def _handle_face_tracking(results, frame_bgr, robot, dog_type: str) -> None:
    """
    Handles face tracking to control robot attitude.

    Args:
        results: MediaPipe face detection results.
        frame_bgr: BGR frame for reference.
        robot: Robot instance.
        dog_type (str): Robot type (L/M/R).
    """
    import mediapipe as mp  # type: ignore

    mp_face_detection = mp.solutions.face_detection

    frame_h, frame_w = frame_bgr.shape[:2]

    value_x = 0.0
    value_y = 0.0
    face_y = 0.0
    rider_x = 9999.0

    detections = getattr(results, "detections", None)
    if detections:
        xy = mp_face_detection.get_key_point(
            detections[0], mp_face_detection.FaceKeyPoint.NOSE_TIP
        )
        face_x = float(xy.x) * float(frame_w)
        face_y = float(xy.y) * float(frame_h)
        value_x = face_x - float(frame_w) / 2.0
        value_y = face_y - float(frame_h) / 2.0
        rider_x = value_x

    # Clamp values (kept consistent with the vendor demos which assume 320x240).
    value_x = max(-55.0, min(55.0, value_x))
    value_y = max(-75.0, min(75.0, value_y))

    if dog_type in ("L", "M"):
        robot.attitude(["y", "p"], [value_x / 9.0, value_y / 15.0])
        return

    if dog_type == "R":
        # Keep the original 240p-tuned behavior but scale to other frame sizes.
        y_ref = float(frame_h) * (190.0 / 240.0)
        y_span = max(1.0, float(frame_h) * (70.0 / 240.0))
        new_height = 75 + int((y_ref - face_y) / y_span * 40.0)
        robot.rider_height(new_height)

        if rider_x == 9999:
            robot.rider_turn(0)
        elif rider_x > 35:
            robot.rider_turn(20)
        elif rider_x < -35:
            robot.rider_turn(-20)
        else:
            robot.rider_turn(0)


def _handle_hand_gesture(results, frame_bgr, robot, dog_type: str, dogtime: float):
    """
    Handles hand gesture recognition to control robot actions.

    Args:
        results: MediaPipe hands detection results.
        frame_bgr: BGR frame.
        robot: Robot instance.
        dog_type (str): Robot type (L/M/R).
        dogtime (float): Last action time.

    Returns:
        Tuple[str, float]: (gesture_name, new_dogtime).
    """
    import mediapipe as mp  # type: ignore

    mp_hands = mp.solutions.hands

    gesture_result = ""
    if not getattr(results, "multi_hand_landmarks", None):
        return gesture_result, dogtime

    frame_height, frame_width = frame_bgr.shape[:2]
    landmark = np.empty((21, 2))
    figure = np.zeros(5)

    for hand_lms in results.multi_hand_landmarks:
        for j, lm in enumerate(hand_lms.landmark):
            x_pos = int(lm.x * frame_width)
            y_pos = int(lm.y * frame_height)
            landmark[j, :] = [x_pos, y_pos]

        for k in range(5):
            if k == 0:
                figure[k] = finger_stretch_detect(
                    landmark[17], landmark[4 * k + 2], landmark[4 * k + 4]
                )
            else:
                figure[k] = finger_stretch_detect(
                    landmark[0], landmark[4 * k + 2], landmark[4 * k + 4]
                )

        gesture_result = detect_hands_gesture([int(f) for f in figure])

    # Trigger action if enough time has passed
    if time.time() > dogtime and gesture_result:
        action_map = GESTURE_ACTION_MAP_LITE if dog_type in ("L", "M") else GESTURE_ACTION_MAP_RIDER
        if gesture_result in action_map:
            robot.action(action_map[gesture_result])
            dogtime = time.time() + (3 if dog_type in ("L", "M") else 5)

    return gesture_result, dogtime


def _handle_pose_following(results, frame_bgr, robot, current_height: int, mp_detector):
    """
    Handles pose following (squat tracking).

    Args:
        results: MediaPipe pose detection results.
        frame_bgr: BGR frame.
        robot: Robot instance.
        current_height (int): Current robot height.
        mp_detector: MediaPipe detector instance.

    Returns:
        int: New robot height.
    """
    import mediapipe as mp  # type: ignore

    mp_pose = mp.solutions.pose

    if getattr(results, "pose_landmarks", None) is None:
        return current_height

    landmarks = results.pose_landmarks.landmark
    knee_angles = get_knee_angle(landmarks, mp_pose)
    body_ratio = get_body_ratio(landmarks, mp_pose)

    avg_angle = (knee_angles[0] + knee_angles[1]) / 2
    new_height = int(115 - (180 - avg_angle) / 90 * 40)

    robot.translation("z", new_height)

    return new_height
