import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
import os
from datetime import datetime
import csv
import smtplib
import ssl
from email.message import EmailMessage
import glob
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

EMAIL_SENDER = os.getenv("EMAIL_SENDER")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")

os.environ["STREAMLIT_WATCH_DIRECTORIES"] = ""
st.title("🛡️ Class Proctoring System with Pose Detection")
st.markdown("Detects head/eye movements and if multiple bodies are present.")

os.makedirs("screenshots", exist_ok=True)
model = YOLO("yolov8n-pose.pt")

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=2,
                                   refine_landmarks=True, min_detection_confidence=0.5,
                                   min_tracking_confidence=0.5)

LEFT_EYE = [33, 133]
RIGHT_EYE = [362, 263]
LEFT_IRIS = [468, 469, 470, 471]
RIGHT_IRIS = [473, 474, 475, 476]

FRAME_WINDOW = st.image([])
run = st.checkbox("Start Camera")
cap = cv2.VideoCapture(0)

# Delay initialization of video writer
out = None


def log_cheating_event(reason, screenshot_path):
    with open("cheating_log.csv", "a", newline='') as file:
        writer = csv.writer(file)
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), reason, screenshot_path])


def save_screenshot(frame, reason):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"screenshots/{reason.replace(' ', '_')}_{timestamp}.jpg"
    cv2.imwrite(filename, frame)
    return filename


def calculate_eye_direction(eye_landmarks, iris_landmarks):
    eye_left = np.array(eye_landmarks[0])
    eye_right = np.array(eye_landmarks[1])
    iris_center = np.mean(np.array(iris_landmarks), axis=0)
    eye_width = np.linalg.norm(eye_right - eye_left)
    relative_position = (iris_center[0] - eye_left[0]) / eye_width
    if relative_position < 0.35:
        return "left"
    elif relative_position > 0.65:
        return "right"
    else:
        return "center"


def calculate_vertical_eye_direction(iris_landmarks, eye_landmarks):
    eye_top = np.array(eye_landmarks[0])
    eye_bottom = np.array(eye_landmarks[1])
    iris_center = np.mean(np.array(iris_landmarks), axis=0)
    eye_height = np.linalg.norm(eye_bottom - eye_top)
    relative_y = (iris_center[1] - eye_top[1]) / eye_height
    return "down" if relative_y > 1.0 else "not_down"


if run:
    # Proper frame dimensions for VideoWriter
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter('recorded_exam.avi', fourcc, 20.0, (frame_width, frame_height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        status = "Fair"
        color = (0, 255, 0)
        cheat_detected = False
        reason = ""

        pose_results = model.predict(frame, conf=0.5, verbose=False)
        num_people = len(pose_results[0].boxes)
        if num_people > 1:
            status = "Cheating - Multiple Bodies Detected"
            color = (0, 0, 255)
            cheat_detected = True
            reason = status

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                ih, iw, _ = frame.shape
                landmarks = [(int(point.x * iw), int(point.y * ih)) for point in face_landmarks.landmark]

                nose_tip = face_landmarks.landmark[1]
                if nose_tip.x < 0.35 or nose_tip.x > 0.65:
                    status = "Cheating - Head Turned"
                    color = (0, 0, 255)
                    cheat_detected = True
                    reason = status

                left_eye = [landmarks[i] for i in LEFT_EYE]
                right_eye = [landmarks[i] for i in RIGHT_EYE]
                left_iris = [landmarks[i] for i in LEFT_IRIS]
                right_iris = [landmarks[i] for i in RIGHT_IRIS]

                left_eye_dir = calculate_eye_direction(left_eye, left_iris)
                right_eye_dir = calculate_eye_direction(right_eye, right_iris)

                left_eye_vertical = calculate_vertical_eye_direction([landmarks[468], landmarks[469]],
                                                                      [landmarks[159], landmarks[145]])
                right_eye_vertical = calculate_vertical_eye_direction([landmarks[473], landmarks[474]],
                                                                       [landmarks[386], landmarks[374]])

                if left_eye_dir == "left" or right_eye_dir == "right":
                    status = "Cheating - Looking Side"
                    color = (0, 0, 255)
                    cheat_detected = True
                    reason = status
                elif left_eye_vertical == "down" and right_eye_vertical == "down":
                    status = "Fair - Looking Down"
                    color = (0, 255, 0)

                x_coords = [pt[0] for pt in landmarks]
                y_coords = [pt[1] for pt in landmarks]
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)
                cv2.rectangle(frame, (x_min, y_min - 30), (x_max, y_min - 5), color, -1)
                cv2.putText(frame, status, (x_min + 10, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 2)
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
        else:
            status = "Cheating - Face Not Visible"
            color = (0, 0, 255)
            cheat_detected = True
            reason = status
            cv2.putText(frame, status, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        if cheat_detected:
            screenshot_path = save_screenshot(frame, reason)
            log_cheating_event(reason, screenshot_path)

        if out:
            out.write(frame)
        FRAME_WINDOW.image(frame, channels="BGR")

    cap.release()
    if out:
        out.release()

# --- Send Report Section ---
st.markdown("---")
st.subheader("📩 Send Report to Proctor")

proctor_email = st.text_input("Enter Proctor's Email")
send_report = st.button("Send Report")


def send_email(to_email):
    msg = EmailMessage()
    msg["Subject"] = "Proctoring Report and Evidence"
    msg["From"] = EMAIL_SENDER
    msg["To"] = to_email
    msg.set_content("Attached are the logs, screenshots, and recorded session from the class proctoring system.")

    if os.path.exists("cheating_log.csv"):
        with open("cheating_log.csv", "rb") as f:
            msg.add_attachment(f.read(), maintype="application", subtype="csv", filename="cheating_log.csv")

    for filepath in glob.glob("screenshots/*.jpg"):
        with open(filepath, "rb") as f:
            msg.add_attachment(f.read(), maintype="image", subtype="jpeg", filename=os.path.basename(filepath))

    if os.path.exists("recorded_exam.avi"):
        with open("recorded_exam.avi", "rb") as f:
            msg.add_attachment(f.read(), maintype="video", subtype="avi", filename="recorded_exam.avi")

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.send_message(msg)


if send_report:
    if proctor_email:
        try:
            send_email(proctor_email)
            st.success(f"Report sent to {proctor_email}")
        except Exception as e:
            st.error(f"Failed to send email: {e}")
    else:
        st.warning("Please enter a valid email address.")
