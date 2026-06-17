from flask import Blueprint, Response, jsonify
import os
import sqlite3
import cv2
import threading
import time
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from scipy.spatial import distance as dist
from imutils import face_utils
import imutils
import dlib
import numpy as np
from PIL import Image

import requests
requests_available = True

import pygame
pygame_available = True

from playsound import playsound
playsound_available = True

import geocoder


# Get the directory where this module is located (real_time folder)
REAL_TIME_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(REAL_TIME_DIR)  # Parent directory (project root)
ROOT_SIGNUP_DB = os.path.join(BASE_DIR, "signup.db")
ROOT_CURRENT_USER_FILE = os.path.join(BASE_DIR, "current_user.txt")

# Create blueprint - templates will be found in the main app's templates folder
real_time_bp = Blueprint("real_time", __name__)

@real_time_bp.record
def on_blueprint_logged(state):
    # This can be used to handle app config if needed
    pass

# Global variables for detection
detection_data = {
    'fatigue_score': 0,
    'ear': 0.3,
    'mar': 0.5,
    'status': 'NORMAL',
    'alarm': False
}

detection_thread = None
detection_running = False
alarm_start_time = None
alarm_playing = False
driver_responded = False
alarm_thread = None
notification_sent = False
processed_frame = None

# Initialize a default black frame
default_frame = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.putText(default_frame, "Waiting for detection to start...", (50, 240), 
           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
# Initialize processed_frame with default_frame so video feed works immediately
processed_frame = default_frame.copy()


def EAR(drivereye):
    """Calculate Eye Aspect Ratio"""
    point1 = dist.euclidean(drivereye[1], drivereye[5])
    point2 = dist.euclidean(drivereye[2], drivereye[4])
    distance = dist.euclidean(drivereye[0], drivereye[3])
    ear_aspect_ratio = (point1 + point2) / (2.0 * distance)
    return ear_aspect_ratio

def MOR(drivermouth):
    """Calculate Mouth Aspect Ratio"""
    point = dist.euclidean(drivermouth[0], drivermouth[6])
    point1 = dist.euclidean(drivermouth[2], drivermouth[10])
    point2 = dist.euclidean(drivermouth[4], drivermouth[8])
    Ypoint = (point1+point2)/2.0
    mouth_aspect_ratio = Ypoint/point
    return mouth_aspect_ratio

def calculate_fatigue_score(ear, mar, eye_closed_frames):
    """
    Calculate fatigue score (0-100) based on EAR, MAR, and eye closure duration
    Higher score = more fatigue/drowsiness
    - EAR: Normal 0.20-0.30, below 0.20 = drowsy, below 0.15 = very drowsy
    - MAR: Normal 0.3-0.5, above 0.75 = yawning, above 1.0 = deep yawn
    - Eye closure: Longer closure = more fatigue
    """
    # EAR component (0-60 points): Lower EAR = higher fatigue (increased from 50 to 60)
    # More sensitive thresholds to reach 70 faster
    # Normal EAR: 0.25, Drowsy: 0.22, Very drowsy: 0.18, Closed: 0.12
    if ear >= 0.25:
        ear_score = 0  # Fully alert
    elif ear >= 0.22:
        ear_score = ((0.25 - ear) / 0.03) * 20  # 0-20 points for slight drowsiness (faster increase)
    elif ear >= 0.18:
        ear_score = 20 + ((0.22 - ear) / 0.04) * 25  # 20-45 points for moderate drowsiness
    elif ear >= 0.12:
        ear_score = 45 + ((0.18 - ear) / 0.06) * 15  # 45-60 points for severe drowsiness
    else:
        ear_score = 60  # Maximum for very closed eyes
    ear_score = min(60, max(0, ear_score))
    
    # MAR component (0-35 points): Higher MAR = yawning = fatigue (increased from 30 to 35)
    # More sensitive - lower threshold for yawning detection
    # Normal MAR: 0.3-0.5, Yawning: 0.65+, Deep yawn: 0.9+
    if mar <= 0.5:
        mar_score = 0  # No yawning
    elif mar <= 0.65:
        mar_score = ((mar - 0.5) / 0.15) * 12  # 0-12 points for slight yawning (lower threshold)
    elif mar <= 0.9:
        mar_score = 12 + ((mar - 0.65) / 0.25) * 18  # 12-30 points for yawning
    else:
        mar_score = 30 + min(5, (mar - 0.9) * 5)  # 30-35 points for deep yawning
    mar_score = min(35, max(0, mar_score))
    
    # Eye closure component (0-25 points): Longer closure = more fatigue (increased from 20 to 25)
    # Faster accumulation - each frame contributes more
    # Each frame is ~0.033 seconds at 30fps, so 10 frames = ~0.33 seconds
    eye_closure_score = min(25, eye_closed_frames * 0.7)  # Max 25 points, faster accumulation (was 0.5)
    
    # Total fatigue score
    fatigue_score = ear_score + mar_score + eye_closure_score
    return int(min(100, max(0, fatigue_score)))

def get_location():
    """Get current device location - prioritize GPS, fallback to IP-based latitude/longitude"""
    try:
        location_info = {}
        coordinates = None
        
        # Method 1: Try to get actual GPS coordinates (only if supported by installed geocoder)
        if geocoder and hasattr(geocoder, "gps"):
            try:
                gps_location = geocoder.gps()
                if gps_location and gps_location.ok and gps_location.latlng:
                    coordinates = (gps_location.latlng[0], gps_location.latlng[1])
                    print(f"Location obtained via GPS: {coordinates}")
            except Exception as e:
                print(f"GPS location attempt failed: {e}")
        elif geocoder:
            print("GPS method not available in installed geocoder; using IP-based location fallbacks.")
        
        # Method 2: If GPS not available, use IP-based geolocation via geocoder
        if not coordinates and geocoder:
            try:
                g = geocoder.ip('me')
                if g.ok:
                    if g.city:
                        location_info['city'] = g.city
                    if g.state or g.region:
                        location_info['state'] = g.state or g.region
                    if g.country:
                        location_info['country'] = g.country
                    if g.latlng and len(g.latlng) >= 2:
                        coordinates = (g.latlng[0], g.latlng[1])
                        print(f"Location obtained via geocoder IP: {coordinates}")
            except Exception as e:
                print(f"Geocoder IP error: {e}")
        
        # Method 3: Fallback to ip-api.com (free, no API key required)
        if not coordinates and requests_available:
            try:
                response = requests.get('http://ip-api.com/json/', timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if data.get('status') == 'success':
                        if data.get('city'):
                            location_info['city'] = data['city']
                        if data.get('regionName'):
                            location_info['state'] = data['regionName']
                        if data.get('country'):
                            location_info['country'] = data['country']
                        if data.get('lat') and data.get('lon'):
                            coordinates = (float(data['lat']), float(data['lon']))
                            print(f"Location obtained via ip-api.com: {coordinates}")
            except Exception as e:
                print(f"ip-api.com error: {e}")
        
        # Method 4: Fallback to ipapi.co (alternative free service)
        if not coordinates and requests_available:
            try:
                response = requests.get('https://ipapi.co/json/', timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if not data.get('error'):
                        if data.get('city'):
                            location_info['city'] = data['city']
                        if data.get('region'):
                            location_info['state'] = data['region']
                        if data.get('country_name'):
                            location_info['country'] = data['country_name']
                        if data.get('latitude') and data.get('longitude'):
                            coordinates = (float(data['latitude']), float(data['longitude']))
                            print(f"Location obtained via ipapi.co: {coordinates}")
            except Exception as e:
                print(f"ipapi.co error: {e}")
        
        # Method 5: Fallback to ipinfo.io (another free service)
        if not coordinates and requests_available:
            try:
                response = requests.get('https://ipinfo.io/json', timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if data.get('loc'):
                        lat, lng = data['loc'].split(',')
                        coordinates = (float(lat), float(lng))
                        if data.get('city'):
                            location_info['city'] = data['city']
                        if data.get('region'):
                            location_info['state'] = data['region']
                        if data.get('country'):
                            location_info['country'] = data['country']
                        print(f"Location obtained via ipinfo.io: {coordinates}")
            except Exception as e:
                print(f"ipinfo.io error: {e}")
        
        # Method 6: Last resort - try httpbin.org to get IP, then geolocate
        if not coordinates and requests_available:
            try:
                # Get public IP first
                ip_response = requests.get('https://api.ipify.org?format=json', timeout=5)
                if ip_response.status_code == 200:
                    ip_data = ip_response.json()
                    public_ip = ip_data.get('ip')
                    if public_ip:
                        # Now geolocate the IP
                        geo_response = requests.get(f'http://ip-api.com/json/{public_ip}', timeout=5)
                        if geo_response.status_code == 200:
                            geo_data = geo_response.json()
                            if geo_data.get('status') == 'success':
                                if geo_data.get('city'):
                                    location_info['city'] = geo_data['city']
                                if geo_data.get('regionName'):
                                    location_info['state'] = geo_data['regionName']
                                if geo_data.get('country'):
                                    location_info['country'] = geo_data['country']
                                if geo_data.get('lat') and geo_data.get('lon'):
                                    coordinates = (float(geo_data['lat']), float(geo_data['lon']))
                                    print(f"Location obtained via ipify + ip-api: {coordinates}")
            except Exception as e:
                print(f"ipify/ip-api fallback error: {e}")
        
        # Format location string
        if coordinates:
            lat, lng = coordinates
            location_parts = []
            if 'city' in location_info:
                location_parts.append(location_info['city'])
            if 'state' in location_info:
                location_parts.append(location_info['state'])
            if 'country' in location_info:
                location_parts.append(location_info['country'])
            
            if location_parts:
                return f"{', '.join(location_parts)} (Latitude: {lat:.6f}, Longitude: {lng:.6f})"
            else:
                return f"Latitude: {lat:.6f}, Longitude: {lng:.6f}"
        elif location_info:
            location_parts = []
            if 'city' in location_info:
                location_parts.append(location_info['city'])
            if 'state' in location_info:
                location_parts.append(location_info['state'])
            if 'country' in location_info:
                location_parts.append(location_info['country'])
            return ', '.join(location_parts) if location_parts else "Location unavailable"
        else:
            print("All location methods failed. Returning 'Location unavailable'")
            return "Location unavailable"
    except Exception as e:
        print(f"Location error: {e}")
        import traceback
        traceback.print_exc()
        return "Location unavailable"

def get_user_email():
    """Get the email of the currently logged-in user from database"""
    try:
        current_username = None
        try:
            with open(ROOT_CURRENT_USER_FILE, 'r') as f:
                current_username = f.read().strip()
        except:
            pass
        
        if not current_username:
            # Fallback: get the most recently registered user
            con = sqlite3.connect(ROOT_SIGNUP_DB)
            cur = con.cursor()
            cur.execute("SELECT email FROM info ORDER BY rowid DESC LIMIT 1")
            data = cur.fetchone()
            con.close()
            if data and data[0]:
                return data[0]
            return None
        
        # Get email for the logged-in user
        con = sqlite3.connect(ROOT_SIGNUP_DB)
        cur = con.cursor()
        cur.execute("SELECT email FROM info WHERE `user` = ?", (current_username,))
        data = cur.fetchone()
        con.close()
        if data and data[0]:
            return data[0]
        return None
    except Exception as e:
        print(f"Error getting user email: {e}")
        return None

def send_emergency_notification(fatigue_score, location):
    """Send emergency notification via email to registered user"""
    try:
        sender_email = "saibabutruproject@gmail.com"
        sender_password = "qlwmjoxzfddcrqns"
        
        user_email = get_user_email()
        
        # Prepare message content
        message_body = f"""EMERGENCY ALERT - Driver Drowsiness Detection System

The driver has been detected with high fatigue levels.

Details:
- Fatigue Score: {fatigue_score}/100
- Status: CRITICAL - No response to alarm for 30+ seconds
- Location: {location}
- Time: {time.strftime('%Y-%m-%d %H:%M:%S')}

Please check on the driver immediately!"""
        
        # Track what was sent
        email_sent = False
        
        # Send email to registered user
        if user_email:
            recipients = [user_email]
            
            msg = MIMEMultipart()
            msg['From'] = sender_email
            msg['To'] = user_email
            msg['Subject'] = "URGENT: Driver Drowsiness Alert"
            msg.attach(MIMEText(message_body, 'plain'))
            
            server = smtplib.SMTP('smtp.gmail.com', 587)
            server.starttls()
            server.login(sender_email, sender_password)
            text = msg.as_string()
            server.sendmail(sender_email, recipients, text)
            server.quit()
            email_sent = True
            print(f"Email sent to registered user: {user_email}")
        
        if not email_sent:
            print(f"NOTIFICATION NOT CONFIGURED - Emergency alert:")
            print(f"  Fatigue Score: {fatigue_score}/100")
            print(f"  Status: CRITICAL - No response to alarm for 30+ seconds")
            print(f"  Location: {location}")
            print(f"  Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print("\nNo valid email found for registered user")
        else:
            print(f"Emergency notification sent to registered user:")
            if email_sent:
                print(f"  - Email sent to: {user_email}")
    except Exception as e:
        print(f"Error sending notification: {e}")
        import traceback
        traceback.print_exc()

def play_single_warning():
    """Play a single warning sound"""
    try:
        if pygame_available:
            pygame.mixer.init()
            alarm_path = os.path.join(REAL_TIME_DIR, 'alarm.mp3')
            pygame.mixer.music.load(alarm_path)
            pygame.mixer.music.play()
            # Wait for sound to finish (max 2 seconds)
            start_time = time.time()
            while pygame.mixer.music.get_busy() and (time.time() - start_time) < 2:
                time.sleep(0.1)
            pygame.mixer.music.stop()
        elif playsound_available:
            alarm_path = os.path.join(REAL_TIME_DIR, 'alarm.mp3')
            playsound(alarm_path)
    except Exception as e:
        print(f"Warning sound error: {e}")

def play_alarm_continuous():
    """Play alarm sound continuously in a separate thread - seamless playback without gaps"""
    global alarm_playing, driver_responded
    
    if pygame_available:
        try:
            pygame.mixer.init()
            alarm_path = os.path.join(REAL_TIME_DIR, 'alarm.mp3')
            pygame.mixer.music.load(alarm_path)
            # Play continuously without gaps - loop seamlessly
            while alarm_playing and not driver_responded:
                try:
                    pygame.mixer.music.play()
                    # Monitor playback and immediately restart when finished (no gap)
                    while pygame.mixer.music.get_busy():
                        if not alarm_playing or driver_responded:
                            pygame.mixer.music.stop()
                            return
                        time.sleep(0.05)  # Check frequently for immediate restart
                    # If still playing and not responded, immediately start next play (no gap)
                    if alarm_playing and not driver_responded:
                        continue  # Loop back immediately to play again
                    else:
                        break
                except Exception as e:
                    print(f"Error playing alarm: {e}")
                    time.sleep(0.1)
                    if not alarm_playing or driver_responded:
                        break
            return
        except Exception as e:
            print(f"PyGame error: {e}, falling back to playsound")
    
    # Fallback to playsound - minimize gaps
    if playsound_available:
        while alarm_playing and not driver_responded:
            try:
                # Try to play with minimal gap
                alarm_path = os.path.join(REAL_TIME_DIR, 'alarm.mp3')
                playsound(alarm_path, block=True)
                # Minimal delay before next play
                if alarm_playing and not driver_responded:
                    time.sleep(0.05)  # Very small gap
                else:
                    break
            except Exception as e:
                print(f"Playsound error: {e}")
                # If error, wait a bit before retry
                time.sleep(0.1)
                if not alarm_playing or driver_responded:
                    break

def run_detection():
    """Run the drowsiness detection in a background thread"""
    global detection_data, detection_running
    global alarm_start_time, alarm_playing, driver_responded, alarm_thread, notification_sent, processed_frame
    
    try:
        detection_running = True
        webcamera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not webcamera.isOpened():
            detection_running = False
            return
        
        svm_predictor_path = os.path.join(REAL_TIME_DIR, 'SVMclassifier.dat')
        EYE_AR_THRESH = 0.25
        EYE_AR_CONSEC_FRAMES = 10
        MOU_AR_THRESH = 0.75
        
        COUNTER = 0
        yawnStatus = False
        yawns = 0
        eyes_open = True
        alarm_start_time = None
        alarm_playing = False
        driver_responded = False
        alarm_thread = None
        notification_sent = False
        
        # Eye closure alarm tracking
        first_eye_closure_time = None
        warning_sound_played = False
        continuous_alarm_started = False
        low_fatigue_start_time = None  # Track when fatigue_score drops below 70
        LOW_FATIGUE_STOP_DELAY = 4.5  # Seconds to wait before stopping alarm when fatigue_score < 70
        
        svm_detector = dlib.get_frontal_face_detector()
        svm_predictor = dlib.shape_predictor(svm_predictor_path)
        (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
        (mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]
        
        while detection_running:
            ret, frame = webcamera.read()
            if not ret:
                break
            
            frame = imutils.resize(frame, width=640)

# Fix all possible issues
            if len(frame.shape) == 3 and frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            frame = np.ascontiguousarray(frame, dtype=np.uint8)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = np.ascontiguousarray(gray, dtype=np.uint8)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces_cv = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
            rects = [dlib.rectangle(int(x), int(y), int(x+w), int(y+h)) for (x, y, w, h) in faces_cv]
            # Initialize default values
            ear = 0.3
            mouEAR = 0.5
            fatigue_score = 0
            eyes_open = True  # Default to eyes open
            mouth_open = False  # Default to mouth closed
            yawnStatus = False  # Reset yawn status for this frame
            
            for rect in rects:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame = np.array(rgb_frame, dtype=np.uint8, order='C')
                shape = svm_predictor(rgb_frame, rect)
                shape = face_utils.shape_to_np(shape)
                leftEye = shape[lStart:lEnd]
                rightEye = shape[rStart:rEnd]
                mouth = shape[mStart:mEnd]
                
                leftEAR = EAR(leftEye)
                rightEAR = EAR(rightEye)
                mouEAR = MOR(mouth)
                ear = (leftEAR + rightEAR) / 2.0
                
                fatigue_score = calculate_fatigue_score(ear, mouEAR, COUNTER)
                
                leftEyeHull = cv2.convexHull(leftEye)
                rightEyeHull = cv2.convexHull(rightEye)
                mouthHull = cv2.convexHull(mouth)
                cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 255), 1)
                cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 255), 1)
                cv2.drawContours(frame, [mouthHull], -1, (0, 255, 0), 1)
                
                # Determine eye state (for display purposes)
                if ear < EYE_AR_THRESH:
                    COUNTER += 1
                    eyes_open = False
                    cv2.putText(frame, "Eyes Closed ", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    COUNTER = 0
                    eyes_open = True
                    cv2.putText(frame, "Eyes Open ", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # ALARM SYSTEM: Trigger based on fatigue score > 70
                if fatigue_score > 70:
                    cv2.putText(frame, "DROWSINESS ALERT! FATIGUE HIGH!", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # Reset low fatigue timer if fatigue score goes back above 70
                    if low_fatigue_start_time is not None:
                        low_fatigue_start_time = None
                    
                    # Start continuous alarm immediately when fatigue score exceeds threshold
                    if not continuous_alarm_started:
                        continuous_alarm_started = True
                        alarm_playing = True
                        alarm_start_time = time.time()
                        driver_responded = False
                        notification_sent = False  # Reset notification flag for new alarm
                        # Start continuous alarm thread immediately
                        if alarm_thread is None or not alarm_thread.is_alive():
                            alarm_thread = threading.Thread(target=play_alarm_continuous, daemon=True)
                            alarm_thread.start()
                    
                    # Ensure alarm keeps playing as long as fatigue score is high
                    if continuous_alarm_started:
                        if not alarm_playing:
                            # Restart alarm if it stopped
                            alarm_playing = True
                            if alarm_start_time is None:
                                alarm_start_time = time.time()
                            if alarm_thread is None or not alarm_thread.is_alive():
                                alarm_thread = threading.Thread(target=play_alarm_continuous, daemon=True)
                                alarm_thread.start()
                        # Reset driver_responded if fatigue is still high
                        if driver_responded:
                            driver_responded = False
                else:
                    # Fatigue score dropped below 70
                    if first_eye_closure_time is not None:
                        first_eye_closure_time = None
                        warning_sound_played = False
                    
                    # If alarm is playing, check if fatigue_score has been below 70 for 4-5 seconds
                    if alarm_playing and continuous_alarm_started:
                        # Track when fatigue_score first dropped below 70
                        if low_fatigue_start_time is None:
                            low_fatigue_start_time = time.time()
                        
                        # Check if fatigue_score has been below 70 for the required duration
                        time_below_threshold = time.time() - low_fatigue_start_time
                        if time_below_threshold >= LOW_FATIGUE_STOP_DELAY:
                            # Fatigue_score has been below 70 for 4-5 seconds, stop the alarm
                            driver_responded = True
                            alarm_playing = False
                            alarm_start_time = None
                            notification_sent = False
                            continuous_alarm_started = False
                            low_fatigue_start_time = None
                        else:
                            # Fatigue_score just dropped below 70, but not long enough - continue alarm
                            # Keep alarm playing and show countdown
                            remaining_time = LOW_FATIGUE_STOP_DELAY - time_below_threshold
                            cv2.putText(frame, f"Alarm will stop in {remaining_time:.1f}s if fatigue stays low", (10, 150), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                
                # Enhanced Yawning Detection with Eye State Consideration
                mouth_open = mouEAR > MOU_AR_THRESH
                prev_yawn_status = yawnStatus
                
                if mouth_open:
                    # Case 1: Eyes Open AND Mouth Open = Genuine Yawning
                    if eyes_open:
                        yawnStatus = True
                        cv2.putText(frame, "YAWNING DETECTED - DROWSINESS ALERT! ", (10, 70), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        output_text = "Yawn Count: " + str(yawns + 1)
                        cv2.putText(frame, output_text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    # Case 2: Eyes Closed AND Mouth Open = Sleeping/Unconscious (More Critical)
                    else:
                        yawnStatus = False  # Not a yawn, but more serious
                        cv2.putText(frame, "CRITICAL: Eyes Closed + Mouth Open!", (10, 70), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        cv2.putText(frame, "POSSIBLE UNCONSCIOUS STATE!", (10, 100), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    # Mouth closed - no yawning
                    yawnStatus = False
                
                # Count yawns (only when transitioning from yawning to not yawning)
                if prev_yawn_status == True and yawnStatus == False and eyes_open:
                    yawns += 1
            
            # Real-time Fatigue Score Dashboard Display
            dashboard_height = 150
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (640, dashboard_height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Display fatigue score prominently (Real-time Dashboard)
            score_color = (0, 255, 0)  # Green
            if fatigue_score > 70:
                score_color = (0, 0, 255)  # Red - Alarm triggers
            elif fatigue_score > 50:
                score_color = (0, 165, 255)  # Orange - Moderate fatigue
            
            cv2.putText(frame, "FATIGUE SCORE", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"{fatigue_score}/100", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, score_color, 3)
            
            # Status indicator (matches alarm threshold)
            if fatigue_score > 70:
                status_text = "CRITICAL - ALARM ACTIVE!"
                cv2.putText(frame, status_text, (200, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            elif fatigue_score > 50:
                status_text = "MODERATE"
                cv2.putText(frame, status_text, (200, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            else:
                status_text = "NORMAL"
                cv2.putText(frame, status_text, (200, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Display EAR and MAR values in dashboard
            # cv2.putText(frame, f"EAR: {ear:.2f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            # cv2.putText(frame, f"MAR: {mouEAR:.2f}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Display eye and mouth state
            eye_state_text = "Eyes: OPEN" if eyes_open else "Eyes: CLOSED"
            mouth_state_text = "Mouth: OPEN" if (mouEAR > MOU_AR_THRESH) else "Mouth: CLOSED"
            eye_color = (0, 255, 0) if eyes_open else (0, 0, 255)
            mouth_color = (0, 0, 255) if (mouEAR > MOU_AR_THRESH) else (0, 255, 0)
            
            cv2.putText(frame, eye_state_text, (200, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, eye_color, 1)
            cv2.putText(frame, mouth_state_text, (200, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, mouth_color, 1)
            
            # Alarm status display
            if continuous_alarm_started and alarm_playing:
                alarm_duration = int(time.time() - alarm_start_time) if alarm_start_time else 0
                cv2.putText(frame, f"CONTINUOUS ALARM: {alarm_duration}s", (10, 130), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Handle continuous alarm and emergency notification
            # Send emergency notification after 30 seconds of continuous alarm with no driver response
            if continuous_alarm_started and alarm_playing and alarm_start_time:
                alarm_duration = time.time() - alarm_start_time
                # Send emergency notification after 30 seconds of continuous alarm
                if alarm_duration > 30 and not notification_sent and not driver_responded:
                    location = get_location()
                    send_emergency_notification(fatigue_score, location)
                    notification_sent = True
                    cv2.putText(frame, "EMERGENCY NOTIFICATION SENT!", (200, 130), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Additional text overlays
            cv2.putText(frame, "EAR: {:.2f}".format(ear), (480, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, "MAR: {:.2f}".format(mouEAR), (480, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, "Visual Behaviour & Machine Learning Drowsiness Detection @ Drowsiness", 
                       (370, 470), cv2.FONT_HERSHEY_COMPLEX, 0.6, (153, 51, 102), 1)
            
            # Store processed frame for streaming
            processed_frame = frame.copy()
            
            # Update detection data with enhanced yawning info
            # Increase fatigue score if eyes closed + mouth open (more critical)
            if not eyes_open and mouEAR > MOU_AR_THRESH:
                fatigue_score = min(100, fatigue_score + 15)  # Add penalty for unconscious state
            
            # Status based on fatigue score (alarm triggers at > 70)
            if fatigue_score > 70:
                status = 'CRITICAL'
                alarm = alarm_playing
            elif fatigue_score > 50:
                status = 'MODERATE'
                alarm = False
            else:
                status = 'NORMAL'
                alarm = False
            
            # Convert numpy bool to Python bool for JSON serialization
            detection_data = {
                'fatigue_score': int(fatigue_score),
                'ear': float(round(ear, 2)),
                'mar': float(round(mouEAR, 2)),
                'status': status,
                'alarm': bool(alarm),
                'eyes_open': bool(eyes_open),
                'mouth_open': bool(mouEAR > MOU_AR_THRESH),
                'yawn_count': int(yawns),
                'is_yawning': bool(yawnStatus),
                'alarm_duration': int(time.time() - alarm_start_time) if alarm_start_time and alarm_playing else 0,
                'continuous_alarm': bool(continuous_alarm_started and alarm_playing)
            }
            
            time.sleep(0.1)
        
        webcamera.release()
        alarm_playing = False
    except Exception as e:
        print(f"Detection error: {e}")
        import traceback
        traceback.print_exc()
        detection_data['status'] = 'ERROR'
    finally:
        detection_running = False
        alarm_playing = False

@real_time_bp.route('/api/detection_data')
def get_detection_data():
    """API endpoint to get current detection data"""
    return jsonify(detection_data)

@real_time_bp.route('/api/start_detection', methods=['POST'])
def start_detection():
    """Start the detection system"""
    global detection_thread, detection_running
    
    if detection_running:
        return jsonify({'success': True, 'message': 'Detection already running'})
    
    try:
        detection_thread = threading.Thread(target=run_detection, daemon=True)
        detection_thread.start()
        return jsonify({'success': True, 'message': 'Detection started'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@real_time_bp.route('/api/stop_detection', methods=['POST'])
def stop_detection():
    """Stop the detection system"""
    global detection_running, alarm_playing
    detection_running = False
    alarm_playing = False
    return jsonify({'success': True, 'message': 'Detection stopped'})

@real_time_bp.route('/api/video_feed')
def video_feed():
    """Video streaming route - sends processed frames as JPEG"""
    def generate():
        global processed_frame, default_frame
        while True:
            try:
                # Check if we have a frame from the detection thread
                frame_to_send = processed_frame if processed_frame is not None else default_frame
                
                if frame_to_send is not None:
                    try:
                        # Encode frame as JPEG
                        ret, buffer = cv2.imencode('.jpg', frame_to_send, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if ret:
                            frame_bytes = buffer.tobytes()
                            yield (b'--frame\r\n'
                                    b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                    except Exception as e:
                        print(f"Error encoding frame: {e}")
                        # Send a black frame on error
                        error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(error_frame, "Error loading frame", (50, 240), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                        ret, buffer = cv2.imencode('.jpg', error_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if ret:
                            frame_bytes = buffer.tobytes()
                            yield (b'--frame\r\n'
                                    b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                else:
                    # If no frame available, send default frame
                    ret, buffer = cv2.imencode('.jpg', default_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ret:
                        frame_bytes = buffer.tobytes()
                        yield (b'--frame\r\n'
                                b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            except Exception as e:
                print(f"Error in video feed generator: {e}")
                time.sleep(0.1)
                continue
            time.sleep(0.033)  # ~30 FPS
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame',
                    headers={'Cache-Control': 'no-cache, no-store, must-revalidate',
                             'Pragma': 'no-cache',
                             'Expires': '0'})

@real_time_bp.route('/api/get_location', methods=['GET'])
def api_get_location():
    """API endpoint to get current location"""
    try:
        location = get_location()
        return jsonify({'success': True, 'location': location})
    except Exception as e:
        return jsonify({'success': False, 'location': 'Location unavailable', 'error': str(e)})

