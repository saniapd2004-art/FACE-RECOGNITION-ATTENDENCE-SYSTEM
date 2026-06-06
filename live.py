import cv2
import face_recognition
import pickle
import numpy as np
import pandas as pd
from datetime import datetime

# load encodings
with open("encodings.pkl", "rb") as f:
    data = pickle.load(f)

video = cv2.VideoCapture(0)

attendance_list = []

def mark_attendance(name):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    attendance_list.append([name, now])
    print(name, "marked present")

while True:
    ret, frame = video.read()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    faces = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, faces)

    for encoding, face_loc in zip(encodings, faces):
        matches = face_recognition.compare_faces(data["encodings"], encoding)
        face_dist = face_recognition.face_distance(data["encodings"], encoding)

        best_match_index = np.argmin(face_dist)

        if matches[best_match_index]:
            name = data["names"][best_match_index]
            mark_attendance(name)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()

# save attendance
df = pd.DataFrame(attendance_list, columns=["Name", "Time"])
df.to_csv("attendance.csv", index=False)