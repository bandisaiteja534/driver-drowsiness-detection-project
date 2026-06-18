# Driver Drowsiness Automatic Detection System (DDAS)

A real-time web application that detects driver drowsiness using a webcam and computer vision. Built with Flask and Python.

---

## What it does

The system monitors a driver's face through the webcam and tracks:
- **Eye Aspect Ratio (EAR)** — detects prolonged eye closure
- **Mouth Aspect Ratio (MAR)** — detects yawning
- **Fatigue Score (0–100)** — increases as drowsiness events accumulate

When the fatigue score crosses a threshold, an alarm is triggered and an email alert with the driver's location is sent.

---

## Why I built this

While I was in a trip last year, I noticed many road accidents and Drowsy driving causes thousands of accidents every year. Most existing solutions require expensive hardware. I wanted to build something that works with just a laptop webcam — no extra equipment needed.

---

## Requirements 
torch==2.2.2
Flask==3.0.3
numpy==1.26.4
opencv-python-headless==4.10.0.84
Pillow==10.4.0
imutils==0.5.4
mediapipe==0.10.30
gunicorn==22.0.0

---

## Tech Stack

- **Backend:** Python 3.10, Flask
- **Computer Vision:** OpenCV, dlib (68-point landmark detection)
- **Deep Learning:** PyTorch, timm (Xception model)
- **Other:** SQLite (user auth), pygame (alarm), geocoder (location)

---

## How to run

```bash
# Clone and navigate
git clone https://github.com/bandisaiteja534/driver-drowsiness-detection-project.git
cd driver-drowsiness-detection-project

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install dlib-19.22.99-cp310-cp310-win_amd64.whl
pip install flask opencv-python==4.9.0.80 torch torchvision
pip install numpy==1.26.4 Pillow timm scipy imutils
pip install playsound==1.2.2 pygame geocoder

# Run
python app.py
```

Open `http://127.0.0.1:5000` in your browser, sign up, go to **Live Feed** and click **Start Detection**.

---

## Challenges faced

Getting dlib to work on Windows was the trickiest part — it's incompatible with numpy 2.x, which required downgrading numpy and switching the face detection backend from dlib's SVM detector to OpenCV's Haar cascade. The landmark prediction still uses dlib.

---

## What I'd improve next

- Make it work on mobile (lighter model)
- Test on more diverse face datasets for better accuracy across lighting conditions
- Add a dashboard for fleet managers to monitor multiple drivers

---

## Project Structure

```
├── app.py                  # Main Flask app
├── real_time/app.py        # Webcam detection logic
├── templates/              # HTML pages
├── static/                 # CSS, JS, assets
├── models/                 # Trained model files
└── notebook.ipynb          # Training and analysis notebook
```


HOME PAGE -
<img width="1901" height="921" alt="Screenshot 2026-06-17 162208" src="https://github.com/user-attachments/assets/72b8631e-ee00-4eaf-aa10-5d8609ce1a2c" />

SIGN IN PAGE -
<img width="1918" height="917" alt="Screenshot 2026-06-17 162224" src="https://github.com/user-attachments/assets/adfe84fe-856d-4bad-b442-7b64abbc11bd" />

LIVE FEED -
<img width="1918" height="922" alt="Screenshot 2026-06-17 162340" src="https://github.com/user-attachments/assets/217b37d5-8932-4491-b689-a87ae34c1527" />

