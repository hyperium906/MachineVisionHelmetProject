import cv2
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from ultralytics import YOLO
import threading
import time

# -------------------------------------------------
# Load YOLO Model
# -------------------------------------------------
MODEL_PATH = "/Users/joshuadupati/PycharmProjects/MachineVision/runs/detect/helmet_yolo_v12_local4/weights/best.pt"
model = YOLO(MODEL_PATH)

CLASS_NAMES = {0: "head", 1: "helmet", 2: "person"}

# -------------------------------------------------
# App Window
# -------------------------------------------------
root = tk.Tk()
root.title("Helmet Detection System")
root.geometry("950x750")
root.configure(bg="#1e1e1e")

panel = tk.Label(root, bg="#1e1e1e")
panel.pack(pady=20)

# Global flags
webcam_running = False
video_running = False
video_paused = False


# -------------------------------------------------
# Utility: Display a frame inside GUI
# -------------------------------------------------
def show_frame(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(frame_rgb).resize((850, 550))
    img_tk = ImageTk.PhotoImage(img_pil)
    panel.config(image=img_tk)
    panel.image = img_tk


# -------------------------------------------------
# IMAGE DETECTION
# -------------------------------------------------
def detect_image():
    path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )
    if not path:
        return

    results = model(path)
    results[0].save("gui_output.jpg")
    img = cv2.imread("gui_output.jpg")
    show_frame(img)


# -------------------------------------------------
# VIDEO DETECTION
# -------------------------------------------------
def detect_video():
    global video_running, video_paused
    video_running = False
    video_paused = False

    path = filedialog.askopenfilename(
        filetypes=[("Video Files", "*.mp4 *.mov *.avi")]
    )
    if not path:
        return

    threading.Thread(target=play_video, args=(path,), daemon=True).start()


def play_video(path):
    global video_running, video_paused
    video_running = True
    video_paused = False

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print("Could not open video.")
        return

    while video_running:
        if video_paused:
            time.sleep(0.1)
            continue

        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        annotated = results[0].plot()
        show_frame(annotated)

    cap.release()
    print("Video playback ended.")


def pause_video():
    global video_paused
    video_paused = True


def resume_video():
    global video_paused
    video_paused = False


def stop_video():
    global video_running
    video_running = False


# -------------------------------------------------
# WEBCAM DETECTION
# -------------------------------------------------
def start_webcam():
    global webcam_running
    webcam_running = True
    threading.Thread(target=webcam_loop, daemon=True).start()


def webcam_loop():
    global webcam_running

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        webcam_running = False
        return

    while webcam_running:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        annotated = results[0].plot()
        show_frame(annotated)

    cap.release()
    print("Webcam closed.")


def stop_webcam():
    global webcam_running
    webcam_running = False


# -------------------------------------------------
# BUTTON GRID LAYOUT
# -------------------------------------------------

button_frame = tk.Frame(root, bg="#1e1e1e")
button_frame.pack(pady=10)

btn_style = {
    "font": ("Arial", 15),
    "bg": "#3a3a3a",
    "fg": "white",
    "activebackground": "#555",
    "width": 18,
    "height": 2,
}

buttons = [
    ("📸 Detect Image", detect_image),
    ("🎥 Open Video", detect_video),
    ("⏸ Pause Video", pause_video),
    ("▶ Resume Video", resume_video),
    ("⛔ Stop Video", stop_video),
    ("📡 Start Webcam", start_webcam),
    ("🛑 Stop Webcam", stop_webcam),
    ("❌ Exit App", root.destroy),
]

# Create 3×3 grid (auto-fills left→right)
row = 0
col = 0

for text, command in buttons:
    btn = tk.Button(button_frame, text=text, command=command, **btn_style)
    btn.grid(row=row, column=col, padx=10, pady=10)

    col += 1
    if col == 3:   # move to next row
        col = 0
        row += 1

root.mainloop()
