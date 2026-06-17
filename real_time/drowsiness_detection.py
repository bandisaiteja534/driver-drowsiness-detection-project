from tkinter import *
import tkinter
from scipy.spatial import distance as dist
from imutils import face_utils
from playsound import playsound
import numpy as np
import imutils
import dlib
import cv2
import time
import threading
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import sqlite3
import json

try:
    import geocoder
except ImportError:
    geocoder = None

try:
    import requests
    requests_available = True
except ImportError:
    requests_available = False

try:
    import pygame
    pygame_available = True
except ImportError:
    pygame_available = False

global yawn_count_threshold, yawn_count, eye_count_threshold, eye_count, emergency_contact, alarm_start_time, alarm_playing, driver_responded

yawn_count_threshold = 50  
yawn_count = 0
eye_count_threshold = 50
eye_count = 0
emergency_contact = ""
alarm_start_time = None
alarm_playing = False
driver_responded = False


main = tkinter.Tk()
main.title("Driver Drowsiness Monitoring")
main.geometry("500x450")

def EAR(drivereye):
    point1 = dist.euclidean(drivereye[1], drivereye[5])
    point2 = dist.euclidean(drivereye[2], drivereye[4])
    # compute the euclidean distance between the horizontal
    distance = dist.euclidean(drivereye[0], drivereye[3])
    # compute the eye aspect ratio
    ear_aspect_ratio = (point1 + point2) / (2.0 * distance)
    return ear_aspect_ratio

def MOR(drivermouth):
    # compute the euclidean distances between the horizontal
    point   = dist.euclidean(drivermouth[0], drivermouth[6])
    # compute the euclidean distances between the vertical
    point1  = dist.euclidean(drivermouth[2], drivermouth[10])
    point2  = dist.euclidean(drivermouth[4], drivermouth[8])
    # taking average
    Ypoint   = (point1+point2)/2.0
    # compute mouth aspect ratio
    mouth_aspect_ratio = Ypoint/point
    return mouth_aspect_ratio

def calculate_fatigue_score(ear, mar, eye_closed_frames):
    """
    Calculate fatigue score based on EAR, MAR, and eye closure duration
    Score ranges from 0-100, where higher score indicates more fatigue
    """
    # Normalize EAR (lower EAR = higher fatigue)
    # Normal EAR is around 0.25-0.30, below 0.25 indicates drowsiness
    ear_score = max(0, (0.25 - ear) / 0.25) * 50  # Max 50 points from EAR
    
    # Normalize MAR (higher MAR = yawning = higher fatigue)
    # Normal MAR is around 0.3-0.5, above 0.75 indicates yawning
    mar_score = max(0, (mar - 0.5) / 0.5) * 30  # Max 30 points from MAR
    
    # Eye closure duration (longer closure = higher fatigue)
    eye_closure_score = min(20, eye_closed_frames / 10)  # Max 20 points
    
    fatigue_score = min(100, ear_score + mar_score + eye_closure_score)
    return int(fatigue_score)

def get_location():
    """Get current device location - prioritize GPS, fallback to IP-based latitude/longitude"""
    try:
        location_info = {}
        coordinates = None
        location_source = None
        
        # Method 1: Try to get actual GPS coordinates (if device has GPS)
        if geocoder:
            try:
                # Try GPS first (if available on device)
                gps_location = geocoder.gps()
                if gps_location and gps_location.ok and gps_location.latlng:
                    coordinates = (gps_location.latlng[0], gps_location.latlng[1])
                    location_source = "GPS"
            except:
                pass
        
        # Method 2: If GPS not available, use IP-based geolocation for local coordinates
        if not coordinates and geocoder:
            try:
                # Get location from IP (provides local latitude/longitude)
                g = geocoder.ip('me')
                if g.ok:
                    # Extract location details
                    if g.city:
                        location_info['city'] = g.city
                    if g.state or g.region:
                        location_info['state'] = g.state or g.region
                    if g.country:
                        location_info['country'] = g.country
                    
                    # Get local coordinates from IP geolocation
                    if g.latlng and len(g.latlng) >= 2:
                        coordinates = (g.latlng[0], g.latlng[1])
                        location_source = "IP Geolocation"
                        
                        # Try reverse geocoding for more accurate address
                        try:
                            reverse = geocoder.osm([coordinates[0], coordinates[1]], method='reverse')
                            if reverse.ok:
                                if reverse.city:
                                    location_info['city'] = reverse.city
                                if reverse.state:
                                    location_info['state'] = reverse.state
                                if reverse.country:
                                    location_info['country'] = reverse.country
                        except:
                            pass
            except Exception as e:
                print(f"Geocoder error: {e}")
        
        # Method 3: Fallback to free IP geolocation API for local coordinates
        if not coordinates and requests_available:
            try:
                response = requests.get('http://ip-api.com/json/', timeout=5)
                if response.status_code == 200:
                    data = response.json()
                    if data.get('status') == 'success':
                        if data.get('city'):
                            location_info['city'] = data['city']
                        if data.get('regionName'):
                            location_info['state'] = data['regionName']
                        if data.get('country'):
                            location_info['country'] = data['country']
                        # Get local latitude and longitude
                        if data.get('lat') and data.get('lon'):
                            coordinates = (float(data['lat']), float(data['lon']))
                            location_source = "IP Geolocation"
            except Exception as e:
                print(f"IP API error: {e}")
        
        # Format location string - always return coordinates if available
        if coordinates:
            lat, lng = coordinates
            location_parts = []
            if 'city' in location_info:
                location_parts.append(location_info['city'])
            if 'state' in location_info:
                location_parts.append(location_info['state'])
            if 'country' in location_info:
                location_parts.append(location_info['country'])
            
            # Always include coordinates, with address if available
            if location_parts:
                return f"{', '.join(location_parts)} (Latitude: {lat:.6f}, Longitude: {lng:.6f})"
            else:
                return f"Latitude: {lat:.6f}, Longitude: {lng:.6f}"
        elif location_info:
            # If we have address but no coordinates, return address
            location_parts = []
            if 'city' in location_info:
                location_parts.append(location_info['city'])
            if 'state' in location_info:
                location_parts.append(location_info['state'])
            if 'country' in location_info:
                location_parts.append(location_info['country'])
            return ', '.join(location_parts) if location_parts else "Location unavailable"
        else:
            return "Location unavailable"
            
    except Exception as e:
        print(f"Location error: {e}")
        return "Location unavailable"

def get_user_email():
    """Get the email of the currently logged-in user from database"""
    try:
        # Read current logged-in username
        current_username = None
        try:
            with open('current_user.txt', 'r') as f:
                current_username = f.read().strip()
        except:
            pass
        
        if not current_username:
            # Fallback: get the most recently registered user
            con = sqlite3.connect('signup.db')
            cur = con.cursor()
            cur.execute("SELECT email FROM info ORDER BY rowid DESC LIMIT 1")
            data = cur.fetchone()
            con.close()
            if data and data[0]:
                return data[0]
            return None
        
        # Get email for the logged-in user
        con = sqlite3.connect('signup.db')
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

def send_emergency_notification(contact, fatigue_score, location):
    """Send emergency notification via email to both emergency contact and registered user"""
    try:
        # SMTP credentials
        sender_email = "saibabutruproject@gmail.com"
        sender_password = "qlwmjoxzfddcrqns"
        
        # Get registered user's email
        user_email = get_user_email()
        
        # Prepare list of recipients
        recipients = []
        if contact and "@" in contact:
            recipients.append(contact)
        if user_email and user_email not in recipients:
            recipients.append(user_email)
        
        if not recipients:
            print(f"EMAIL NOT CONFIGURED - Emergency alert:")
            print(f"  Fatigue Score: {fatigue_score}/100")
            print(f"  Status: CRITICAL - No response to alarm for 30+ seconds")
            print(f"  Location: {location}")
            print(f"  Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print("\nNo valid email recipients found (emergency contact or user email)")
            return
        
        # Create email message
        msg = MIMEMultipart()
        msg['From'] = sender_email
        msg['To'] = ", ".join(recipients)
        msg['Subject'] = "URGENT: Driver Drowsiness Alert"
        
        body = f"""
EMERGENCY ALERT - Driver Drowsiness Detection System

The driver has been detected with high fatigue levels.

Details:
- Fatigue Score: {fatigue_score}/100
- Status: CRITICAL - No response to alarm for 30+ seconds
- Location: {location}
- Time: {time.strftime('%Y-%m-%d %H:%M:%S')}

Please check on the driver immediately!
        """
        
        msg.attach(MIMEText(body, 'plain'))
        
        # Send email
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(sender_email, sender_password)
        text = msg.as_string()
        server.sendmail(sender_email, recipients, text)
        server.quit()
        
        print(f"Emergency notification sent to: {', '.join(recipients)}")
        
    except Exception as e:
        print(f"Error sending notification: {e}")
        print(f"Emergency alert details: Fatigue Score: {fatigue_score}, Location: {location}")

def play_alarm_continuous():
    """Play alarm sound continuously in a separate thread"""
    global alarm_playing, driver_responded
    
    if pygame_available:
        try:
            pygame.mixer.init()
            pygame.mixer.music.load('alarm.mp3')
            while alarm_playing and not driver_responded:
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    if not alarm_playing or driver_responded:
                        pygame.mixer.music.stop()
                        break
                    time.sleep(0.1)
            return
        except Exception as e:
            print(f"PyGame error: {e}, falling back to playsound")
    
    # Fallback to playsound if pygame fails or is not available
    while alarm_playing and not driver_responded:
        try:
            playsound('alarm.mp3')
            time.sleep(0.1)  # Small delay to prevent excessive CPU usage
        except:
            time.sleep(0.5)  # If playsound fails, wait a bit before retrying
    
def startMonitoring():
    global yawn_count_threshold, yawn_count, eye_count_threshold, eye_count
    global emergency_contact, alarm_start_time, alarm_playing, driver_responded
    
    if not emergency_contact:
        pathlabel.config(text="Please enter emergency contact first!")
        return
    
    pathlabel.config(text="          Webcam Connected Successfully")
    webcamera = cv2.VideoCapture(0)
    svm_predictor_path = 'SVMclassifier.dat'
    EYE_AR_THRESH = 0.25
    EYE_AR_CONSEC_FRAMES = 10
    MOU_AR_THRESH = 0.75

    COUNTER = 0
    yawnStatus = False
    yawns = 0
    alarm_start_time = None
    alarm_playing = False
    driver_responded = False
    alarm_thread = None
    notification_sent = False
    
    svm_detector = dlib.get_frontal_face_detector()
    svm_predictor = dlib.shape_predictor(svm_predictor_path)
    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
    (mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]
    
    while True:
        ret, frame = webcamera.read()
        if not ret:
            break
        frame = imutils.resize(frame, width=640)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        prev_yawn_status = yawnStatus
        rects = svm_detector(gray, 0)
        
        # Initialize default values
        ear = 0.3
        mouEAR = 0.5
        fatigue_score = 0
        
        for rect in rects:
            shape = svm_predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)
            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
            mouth = shape[mStart:mEnd]
            leftEAR = EAR(leftEye)
            rightEAR = EAR(rightEye)
            mouEAR = MOR(mouth)
            ear = (leftEAR + rightEAR) / 2.0
            
            # Calculate fatigue score
            fatigue_score = calculate_fatigue_score(ear, mouEAR, COUNTER)
            
            leftEyeHull = cv2.convexHull(leftEye)
            rightEyeHull = cv2.convexHull(rightEye)
            mouthHull = cv2.convexHull(mouth)
            cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 255), 1)
            cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 255), 1)
            cv2.drawContours(frame, [mouthHull], -1, (0, 255, 0), 1)
            
            if ear < EYE_AR_THRESH:
                COUNTER += 1
                cv2.putText(frame, "Eyes Closed ", (10, 30),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if COUNTER >= EYE_AR_CONSEC_FRAMES:
                    cv2.putText(frame, "DROWSINESS ALERT!", (10, 50),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    eye_count += 1
                    if eye_count >= eye_count_threshold:
                        eye_count = 0
            else:
                COUNTER = 0
                cv2.putText(frame, "Eyes Open ", (10, 30),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                # Driver responded (eyes open) - reset alarm
                if alarm_playing:
                    driver_responded = True
                    alarm_playing = False
                    alarm_start_time = None
                    notification_sent = False
            
            if mouEAR > MOU_AR_THRESH:
                cv2.putText(frame, "Yawning, DROWSINESS ALERT! ", (10, 70),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                yawnStatus = True
                output_text = "Yawn Count: " + str(yawns + 1)
                cv2.putText(frame, output_text, (10,100),cv2.FONT_HERSHEY_SIMPLEX, 0.7,(255,0,0),2)
                yawn_count += 1
                if yawn_count >= yawn_count_threshold:
                    yawn_count = 0
            else:
                yawnStatus = False
                # Driver responded (not yawning) - reset alarm
                if alarm_playing and fatigue_score < 20:
                    driver_responded = True
                    alarm_playing = False
                    alarm_start_time = None
                    notification_sent = False
            
            if prev_yawn_status == True and yawnStatus == False:
                yawns+=1
        
        # Real-time Fatigue Score Dashboard Display
        # Create dashboard overlay
        dashboard_height = 150
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (640, dashboard_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Display fatigue score prominently
        score_color = (0, 255, 0)  # Green
        if fatigue_score > 20:
            score_color = (0, 0, 255)  # Red
        elif fatigue_score > 10:
            score_color = (0, 165, 255)  # Orange
        
        cv2.putText(frame, "FATIGUE SCORE", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"{fatigue_score}/100", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, score_color, 3)
        
        # Status indicator
        if fatigue_score > 20:
            status_text = "CRITICAL - ALERT!"
            cv2.putText(frame, status_text, (200, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        elif fatigue_score > 10:
            status_text = "MODERATE"
            cv2.putText(frame, status_text, (200, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        else:
            status_text = "NORMAL"
            cv2.putText(frame, status_text, (200, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Display EAR and MAR values
        cv2.putText(frame, f"EAR: {ear:.2f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"MAR: {mouEAR:.2f}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Alarm status
        if alarm_playing:
            alarm_duration = int(time.time() - alarm_start_time) if alarm_start_time else 0
            cv2.putText(frame, f"ALARM: {alarm_duration}s", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Handle alarm logic
        if fatigue_score > 20:
            if not alarm_playing:
                # Start alarm
                alarm_playing = True
                alarm_start_time = time.time()
                driver_responded = False
                # Start alarm in separate thread
                if alarm_thread is None or not alarm_thread.is_alive():
                    alarm_thread = threading.Thread(target=play_alarm_continuous, daemon=True)
                    alarm_thread.start()
            
            # Check if alarm has been playing for more than 30 seconds
            if alarm_start_time and not driver_responded:
                alarm_duration = time.time() - alarm_start_time
                if alarm_duration > 30 and not notification_sent:
                    # Send emergency notification
                    location = get_location()
                    send_emergency_notification(emergency_contact, fatigue_score, location)
                    notification_sent = True
                    cv2.putText(frame, "EMERGENCY NOTIFICATION SENT!", (200, 130), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            # Fatigue score dropped below threshold - stop alarm
            if alarm_playing:
                driver_responded = True
                alarm_playing = False
                alarm_start_time = None
                notification_sent = False
        
        # Original text overlays (moved down to avoid overlap)
        cv2.putText(frame, "EAR: {:.2f}".format(ear), (480, 30),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, "MAR: {:.2f}".format(mouEAR), (480, 60),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame,"Visual Behaviour & Machine Learning Drowsiness Detection @ Drowsiness",(370,470),cv2.FONT_HERSHEY_COMPLEX,0.6,(153,51,102),1)
        
        cv2.imshow("Frame Press 'q' for exit", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            alarm_playing = False
            break
    
    alarm_playing = False
    cv2.destroyAllWindows()
    webcamera.release()    


  

font = ('times', 16, 'bold')
title = Label(main, text='Driver Drowsiness Monitoring System using Visual\n               Behaviour and Machine Learning',anchor=W, justify=LEFT)
title.config(bg='black', fg='white')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)


font1 = ('times', 14, 'bold')

# Emergency Contact Input
contact_label = Label(main, text="Emergency Contact (Email/Phone):")
contact_label.config(font=font1)
contact_label.place(x=50, y=150)

contact_entry = Entry(main, width=30)
contact_entry.config(font=font1)
contact_entry.place(x=50, y=175)

def save_emergency_contact():
    global emergency_contact
    emergency_contact = contact_entry.get()
    if emergency_contact:
        pathlabel.config(text=f"Emergency Contact Saved: {emergency_contact[:20]}...")
    else:
        pathlabel.config(text="Please enter emergency contact!")

save_contact_btn = Button(main, text="Save Contact", command=save_emergency_contact)
save_contact_btn.config(font=('times', 10, 'bold'))
save_contact_btn.place(x=350, y=173)

upload = Button(main, text="Start Behaviour Monitoring Using Webcam", command=startMonitoring)
upload.place(x=50,y=220)
upload.config(font=font1)  

pathlabel = Label(main)
pathlabel.config(bg='DarkOrange1', fg='white')  
pathlabel.config(font=font1)           
pathlabel.place(x=50,y=270)


main.config(bg='chocolate1')
main.mainloop()
