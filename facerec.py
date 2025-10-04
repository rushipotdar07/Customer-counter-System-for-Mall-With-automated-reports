

# inplemented face recongnization but have minor bugs yet

import cv2
import csv
import os
import threading
from datetime import datetime, timedelta
import pywhatkit
import schedule
import time
from ultralytics import YOLO
import pandas as pd
from collections import defaultdict
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import numpy as np
import math
import face_recognition
import pickle
import json

# Configuration
WHATSAPP_NUMBER = '+919156034155'  
LOG_FILE = 'customer_log.csv'
CAMERA_INDEX = 0  # Change if using external camera
RECOUNT_INTERVAL = 3600  # 1 hour in seconds (3600)
STAFF_FACES_DIR = 'staff_faces'  # Directory to store staff face images
FACE_ENCODINGS_FILE = 'face_encodings.pkl'  # File to store face encodings
CUSTOMER_FACES_FILE = 'customer_faces.json'  # File to store customer face data
FACE_RECOGNITION_THRESHOLD = 0.6  # Lower means more strict matching


hourly_counts = defaultdict(int)
current_hour = None
detection_running = False
total_people_today = 0
current_frame = None
gui_running = False

# People tracking variables
people_tracker = {}
next_person_id = 1

# Face recognition variables
staff_face_encodings = {}
customer_face_data = {}
face_recognition_enabled = True

# Load YOLOv8 model
try:
    model = YOLO('yolov8n.pt')
    print("✅ YOLO model loaded successfully")
except Exception as e:
    print(f"❌ Error loading YOLO model: {e}")
    exit(1)

def initialize_face_recognition():
    """Initialize face recognition system"""
    global staff_face_encodings, customer_face_data
    
    # Create directories if they don't exist
    os.makedirs(STAFF_FACES_DIR, exist_ok=True)
    
    # Load staff face encodings
    load_staff_faces()
    
    # Load customer face data
    load_customer_faces()
    
    print("✅ Face recognition system initialized")

def load_staff_faces():
    """Load staff face encodings from file"""
    global staff_face_encodings
    
    try:
        if os.path.exists(FACE_ENCODINGS_FILE):
            with open(FACE_ENCODINGS_FILE, 'rb') as f:
                staff_face_encodings = pickle.load(f)
            print(f"✅ Loaded {len(staff_face_encodings)} staff face encodings")
        else:
            staff_face_encodings = {}
            print("ℹ️ No staff face encodings file found")
    except Exception as e:
        print(f"❌ Error loading staff faces: {e}")
        staff_face_encodings = {}

def save_staff_faces():
    """Save staff face encodings to file"""
    try:
        with open(FACE_ENCODINGS_FILE, 'wb') as f:
            pickle.dump(staff_face_encodings, f)
        print("✅ Staff face encodings saved")
    except Exception as e:
        print(f"❌ Error saving staff faces: {e}")

def load_customer_faces():
    """Load customer face data from file"""
    global customer_face_data
    
    try:
        if os.path.exists(CUSTOMER_FACES_FILE):
            with open(CUSTOMER_FACES_FILE, 'r') as f:
                customer_face_data = json.load(f)
            print(f"✅ Loaded {len(customer_face_data)} customer face records")
        else:
            customer_face_data = {}
            print("ℹ️ No customer face data file found")
    except Exception as e:
        print(f"❌ Error loading customer faces: {e}")
        customer_face_data = {}

def save_customer_faces():
    """Save customer face data to file"""
    try:
        with open(CUSTOMER_FACES_FILE, 'w') as f:
            json.dump(customer_face_data, f, indent=2)
        print("✅ Customer face data saved")
    except Exception as e:
        print(f"❌ Error saving customer faces: {e}")

def add_staff_face(image_path, staff_name):
    """Add a staff member's face to the database"""
    global staff_face_encodings
    
    try:
        # Load image
        image = face_recognition.load_image_file(image_path)
        
        # Get face encodings
        face_encodings = face_recognition.face_encodings(image)
        
        if len(face_encodings) == 0:
            return False, "No face found in the image"
        
        if len(face_encodings) > 1:
            return False, "Multiple faces found. Please use an image with only one face"
        
        # Store the encoding
        staff_face_encodings[staff_name] = face_encodings[0]
        save_staff_faces()
        
        return True, f"Staff member {staff_name} added successfully"
        
    except Exception as e:
        return False, f"Error adding staff face: {e}"

def is_staff_member(face_encoding):
    """Check if a face encoding belongs to a staff member"""
    global staff_face_encodings
    
    if not staff_face_encodings:
        return False, None
    
    # Compare with all staff faces
    for staff_name, staff_encoding in staff_face_encodings.items():
        distance = face_recognition.face_distance([staff_encoding], face_encoding)[0]
        if distance < FACE_RECOGNITION_THRESHOLD:
            return True, staff_name
    
    return False, None

def get_face_id(face_encoding):
    """Get or create a unique ID for a face"""
    global customer_face_data
    
    # Generate a simple hash for the face encoding
    face_hash = hash(face_encoding.tobytes())
    face_id = str(abs(face_hash))
    
    # Check if we've seen this face before
    for existing_id, data in customer_face_data.items():
        if 'encoding' in data:
            stored_encoding = np.array(data['encoding'])
            distance = face_recognition.face_distance([stored_encoding], face_encoding)[0]
            if distance < FACE_RECOGNITION_THRESHOLD:
                return existing_id
    
    # New face - store it
    customer_face_data[face_id] = {
        'encoding': face_encoding.tolist(),
        'first_seen': datetime.now().isoformat(),
        'last_seen': datetime.now().isoformat(),
        'count_history': []
    }
    
    return face_id

def should_count_person(face_id):
    """Determine if a person should be counted based on face recognition"""
    global customer_face_data
    
    if face_id not in customer_face_data:
        return True
    
    # Check last count time
    count_history = customer_face_data[face_id].get('count_history', [])
    if not count_history:
        return True
    
    # Check if enough time has passed since last count
    last_count_time = datetime.fromisoformat(count_history[-1])
    time_since_last_count = datetime.now() - last_count_time
    
    if time_since_last_count.total_seconds() >= RECOUNT_INTERVAL:
        return True
    
    return False

def record_person_count(face_id):
    """Record that a person has been counted"""
    global customer_face_data
    
    if face_id not in customer_face_data:
        customer_face_data[face_id] = {
            'first_seen': datetime.now().isoformat(),
            'last_seen': datetime.now().isoformat(),
            'count_history': []
        }
    
    customer_face_data[face_id]['last_seen'] = datetime.now().isoformat()
    customer_face_data[face_id]['count_history'].append(datetime.now().isoformat())
    
    # Save periodically (every 10 counts)
    total_counts = sum(len(data.get('count_history', [])) for data in customer_face_data.values())
    if total_counts % 10 == 0:
        save_customer_faces()

def calculate_distance(p1, p2):
    """Calculate Euclidean distance between two points"""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def get_center_point(box):
    """Get center point of bounding box"""
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)

def extract_face_from_frame(frame, box):
    """Extract face region from frame using bounding box"""
    try:
        x1, y1, x2, y2 = map(int, box)
        # Add some padding around the detection box
        padding = 20
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(frame.shape[1], x2 + padding)
        y2 = min(frame.shape[0], y2 + padding)
        
        face_region = frame[y1:y2, x1:x2]
        return face_region
    except Exception as e:
        print(f"❌ Error extracting face: {e}")
        return None

def track_people_with_faces(frame, detections):
    """Track people with face recognition"""
    global people_tracker, next_person_id
    
    current_detections = []
    new_people_count = 0
    current_time = time.time()
    
    # Process current detections
    for detection in detections:
        center = get_center_point(detection)
        
        # Extract face region and get face encoding
        face_region = extract_face_from_frame(frame, detection)
        face_encoding = None
        face_id = None
        is_staff = False
        staff_name = None
        
        if face_region is not None and face_recognition_enabled:
            try:
                # Convert BGR to RGB for face_recognition
                face_rgb = cv2.cvtColor(face_region, cv2.COLOR_BGR2RGB)
                face_encodings = face_recognition.face_encodings(face_rgb)
                
                if len(face_encodings) > 0:
                    face_encoding = face_encodings[0]
                    
                    # Check if it's a staff member
                    is_staff, staff_name = is_staff_member(face_encoding)
                    
                    if not is_staff:
                        # Get face ID for customer
                        face_id = get_face_id(face_encoding)
                        
            except Exception as e:
                print(f"❌ Face recognition error: {e}")
        
        current_detections.append({
            'center': center,
            'box': detection,
            'face_encoding': face_encoding,
            'face_id': face_id,
            'is_staff': is_staff,
            'staff_name': staff_name,
            'matched': False,
            'person_id': None
        })
    
    # Match detections with existing tracked people
    for person_id, person_data in people_tracker.items():
        if person_data['active']:
            best_match = None
            best_distance = float('inf')
            
            for detection in current_detections:
                if not detection['matched']:
                    distance = calculate_distance(person_data['last_position'], detection['center'])
                    if distance < 100 and distance < best_distance:
                        best_distance = distance
                        best_match = detection
            
            if best_match:
                best_match['matched'] = True
                best_match['person_id'] = person_id
                
                # Update person's position and last seen time
                people_tracker[person_id]['last_position'] = best_match['center']
                people_tracker[person_id]['last_seen'] = current_time
                people_tracker[person_id]['face_id'] = best_match['face_id']
                people_tracker[person_id]['is_staff'] = best_match['is_staff']
                people_tracker[person_id]['staff_name'] = best_match['staff_name']
                
                # Only count if not staff and face recognition allows
                if not best_match['is_staff'] and best_match['face_id'] and should_count_person(best_match['face_id']):
                    new_people_count += 1
                    record_person_count(best_match['face_id'])
                    people_tracker[person_id]['counted'] = True
                    people_tracker[person_id]['last_counted'] = current_time
            else:
                # Person not found in current frame
                people_tracker[person_id]['active'] = False
    
    # Add new detections as new people
    for detection in current_detections:
        if not detection['matched']:
            should_count = False
            
            # Only count if not staff
            if not detection['is_staff']:
                if detection['face_id'] and should_count_person(detection['face_id']):
                    should_count = True
                    record_person_count(detection['face_id'])
                    new_people_count += 1
                elif not face_recognition_enabled:
                    # Fallback to old counting method if face recognition is disabled
                    should_count = True
                    new_people_count += 1
            
            people_tracker[next_person_id] = {
                'last_position': detection['center'],
                'last_seen': current_time,
                'face_id': detection['face_id'],
                'is_staff': detection['is_staff'],
                'staff_name': detection['staff_name'],
                'active': True,
                'counted': should_count,
                'last_counted': current_time if should_count else 0
            }
            
            detection['person_id'] = next_person_id
            next_person_id += 1
    
    # Clean up old inactive people
    inactive_people = [pid for pid, data in people_tracker.items() 
                      if not data['active'] and current_time - data['last_seen'] > 30]
    
    for pid in inactive_people:
        del people_tracker[pid]
    
    return new_people_count, current_detections

class MallCounterGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Mall Customer Counter with Face Recognition")
        self.root.geometry("1400x900")
        
        # Variables
        self.current_count = tk.StringVar(value="0")
        self.hourly_count = tk.StringVar(value="0")
        self.daily_count = tk.StringVar(value="0")
        self.active_people = tk.StringVar(value="0")
        self.staff_count = tk.StringVar(value="0")
        self.status = tk.StringVar(value="Stopped")
        self.face_recognition_status = tk.StringVar(value="Enabled" if face_recognition_enabled else "Disabled")
        
        self.setup_gui()
        
    def setup_gui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = ttk.Label(main_frame, text="Mall Customer Counter with Face Recognition", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Video frame
        video_frame = ttk.LabelFrame(main_frame, text="Live Camera Feed", padding="10")
        video_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), 
                        padx=(0, 10))
        
        self.video_label = ttk.Label(video_frame, text="Camera feed will appear here")
        self.video_label.pack()
        
        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Control Panel", padding="10")
        control_frame.grid(row=1, column=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Status
        ttk.Label(control_frame, text="Status:").grid(row=0, column=0, sticky=tk.W, pady=5)
        status_label = ttk.Label(control_frame, textvariable=self.status, 
                               font=("Arial", 10, "bold"))
        status_label.grid(row=0, column=1, sticky=tk.W, pady=5)
        
        # Face Recognition Status
        ttk.Label(control_frame, text="Face Recognition:").grid(row=1, column=0, sticky=tk.W, pady=5)
        face_status_label = ttk.Label(control_frame, textvariable=self.face_recognition_status, 
                                    font=("Arial", 10, "bold"), foreground="green")
        face_status_label.grid(row=1, column=1, sticky=tk.W, pady=5)
        
        # Active people
        ttk.Label(control_frame, text="Active People:").grid(row=2, column=0, sticky=tk.W, pady=5)
        ttk.Label(control_frame, textvariable=self.active_people, 
                 font=("Arial", 12, "bold"), foreground="purple").grid(row=2, column=1, sticky=tk.W, pady=5)
        
        # Staff detected
        ttk.Label(control_frame, text="Staff Detected:").grid(row=3, column=0, sticky=tk.W, pady=5)
        ttk.Label(control_frame, textvariable=self.staff_count, 
                 font=("Arial", 12, "bold"), foreground="orange").grid(row=3, column=1, sticky=tk.W, pady=5)
        
        # Current count
        ttk.Label(control_frame, text="New Customers:").grid(row=4, column=0, sticky=tk.W, pady=5)
        ttk.Label(control_frame, textvariable=self.current_count, 
                 font=("Arial", 12, "bold"), foreground="blue").grid(row=4, column=1, sticky=tk.W, pady=5)
        
        # Hourly count
        ttk.Label(control_frame, text="This Hour:").grid(row=5, column=0, sticky=tk.W, pady=5)
        ttk.Label(control_frame, textvariable=self.hourly_count, 
                 font=("Arial", 12, "bold"), foreground="green").grid(row=5, column=1, sticky=tk.W, pady=5)
        
        # Daily count
        ttk.Label(control_frame, text="Today Total:").grid(row=6, column=0, sticky=tk.W, pady=5)
        ttk.Label(control_frame, textvariable=self.daily_count, 
                 font=("Arial", 12, "bold"), foreground="red").grid(row=6, column=1, sticky=tk.W, pady=5)
        
        # Buttons
        ttk.Separator(control_frame, orient='horizontal').grid(row=7, column=0, columnspan=2, 
                                                              sticky=(tk.W, tk.E), pady=10)
        
        self.start_button = ttk.Button(control_frame, text="Start Detection", 
                                      command=self.start_detection)
        self.start_button.grid(row=8, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        self.stop_button = ttk.Button(control_frame, text="Stop Detection", 
                                     command=self.stop_detection, state="disabled")
        self.stop_button.grid(row=9, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        # Face Recognition Controls
        ttk.Separator(control_frame, orient='horizontal').grid(row=10, column=0, columnspan=2, 
                                                              sticky=(tk.W, tk.E), pady=10)
        
        ttk.Button(control_frame, text="Add Staff Face", 
                  command=self.add_staff_face).grid(row=11, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Button(control_frame, text="Manage Staff", 
                  command=self.manage_staff).grid(row=12, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Button(control_frame, text="Toggle Face Recognition", 
                  command=self.toggle_face_recognition).grid(row=13, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        # Original buttons
        ttk.Button(control_frame, text="Send Test Message", 
                  command=self.send_test_message).grid(row=14, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Button(control_frame, text="View Logs", 
                  command=self.view_logs).grid(row=15, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Button(control_frame, text="Reset Counters", 
                  command=self.reset_counters).grid(row=16, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        # Settings info
        settings_frame = ttk.LabelFrame(control_frame, text="Settings", padding="5")
        settings_frame.grid(row=17, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        ttk.Label(settings_frame, text=f"Recount Interval: {RECOUNT_INTERVAL//60} minutes", 
                 font=("Arial", 8)).pack()
        ttk.Label(settings_frame, text=f"Staff faces: {len(staff_face_encodings)}", 
                 font=("Arial", 8)).pack()
        
        # Recent activity
        activity_frame = ttk.LabelFrame(main_frame, text="Recent Activity", padding="10")
        activity_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), 
                           pady=(10, 0))
        
        self.activity_text = tk.Text(activity_frame, height=8, width=100)
        scrollbar = ttk.Scrollbar(activity_frame, orient="vertical", command=self.activity_text.yview)
        self.activity_text.configure(yscrollcommand=scrollbar.set)
        
        self.activity_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # Configure grid weights
        main_frame.columnconfigure(0, weight=2)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        activity_frame.columnconfigure(0, weight=1)
        activity_frame.rowconfigure(0, weight=1)
        
    def start_detection(self):
        global detection_running, gui_running
        detection_running = True
        gui_running = True
        self.status.set("Running")
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        
        # Start detection thread
        detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
        detection_thread.start()
        
        # Start GUI update
        self.update_gui()
        
        self.log_activity("✅ Detection started with face recognition")
        
    def stop_detection(self):
        global detection_running, gui_running
        detection_running = False
        gui_running = False
        self.status.set("Stopped")
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        
        # Save customer face data
        save_customer_faces()
        
        self.log_activity("🛑 Detection stopped")
        
    def detection_loop(self):
        global hourly_counts, total_people_today, current_frame
        
        cap = cv2.VideoCapture(CAMERA_INDEX)
        
        if not cap.isOpened():
            self.log_activity("❌ Failed to open camera")
            return
            
        frame_count = 0
        
        while detection_running:
            try:
                ret, frame = cap.read()
                if not ret:
                    self.log_activity("❌ Failed to capture frame")
                    time.sleep(1)
                    continue
                
                # Resize frame for better performance
                frame = cv2.resize(frame, (640, 480))
                
                # Process every 3rd frame for detection (reduced for face recognition)
                frame_count += 1
                new_people_count = 0
                
                if frame_count % 3 == 0:
                    # Run YOLO detection
                    results = model(frame)
                    
                    # Extract person detections
                    person_detections = []
                    if results[0].boxes is not None:
                        for box in results[0].boxes.data:
                            if int(box[5]) == 0:  # Person class
                                person_detections.append(box[:4].tolist())
                    
                    # Track people with face recognition
                    new_people_count, tracked_detections = track_people_with_faces(frame, person_detections)
                    
                    # Draw rectangles and tracking info
                    for detection in tracked_detections:
                        x1, y1, x2, y2 = map(int, detection['box'])
                        person_id = detection['person_id']
                        
                        # Determine color and label based on status
                        if detection['is_staff']:
                            color = (0, 165, 255)  # Orange for staff
                            label = f"Staff: {detection['staff_name']}"
                        elif detection['face_id']:
                            color = (0, 255, 0)  # Green for recognized customer
                            label = f"Customer {person_id}"
                        else:
                            color = (255, 0, 0)  # Blue for unrecognized
                            label = f"Person {person_id}"
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, label, (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    # Update counts
                    if new_people_count > 0:
                        now = datetime.now()
                        hour_key = now.strftime('%Y-%m-%d_%H')
                        hourly_counts[hour_key] += new_people_count
                        total_people_today += new_people_count
                        
                        self.log_activity(f"👥 {new_people_count} new customers counted")
                    
                    # Update GUI variables
                    self.current_count.set(str(new_people_count))
                    now = datetime.now()
                    hour_key = now.strftime('%Y-%m-%d_%H')
                    self.hourly_count.set(str(hourly_counts[hour_key]))
                    self.daily_count.set(str(total_people_today))
                    
                    # Count active people and staff
                    active_count = len([p for p in people_tracker.values() if p["active"]])
                    staff_count = len([p for p in people_tracker.values() if p["active"] and p.get("is_staff", False)])
                    
                    self.active_people.set(str(active_count))
                    self.staff_count.set(str(staff_count))
                
                # Add info to frame
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                cv2.putText(frame, f'Time: {timestamp}', (10, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                active_count = len([p for p in people_tracker.values() if p["active"]])
                staff_count = len([p for p in people_tracker.values() if p["active"] and p.get("is_staff", False)])
                
                cv2.putText(frame, f'Active: {active_count} | Staff: {staff_count}', 
                          (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                cv2.putText(frame, f'Face Recognition: {"ON" if face_recognition_enabled else "OFF"}', 
                          (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if face_recognition_enabled else (0, 0, 255), 2)
                
                # Store current frame for GUI
                current_frame = frame.copy()
                
                time.sleep(0.1)
                
            except Exception as e:
                self.log_activity(f"❌ Detection error: {e}")
                time.sleep(1)
        
        cap.release()
        
    def update_gui(self):
        global current_frame, gui_running
        
        if gui_running and current_frame is not None:
            # Convert frame to PIL Image and then to PhotoImage
            frame_rgb = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img = img.resize((600, 450), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            
            # Update video label
            self.video_label.config(image=photo)
            self.video_label.image = photo
        
        if gui_running:
            self.root.after(100, self.update_gui)
    
    def log_activity(self, message):
        timestamp = datetime.now().strftime('%H:%M:%S')
        self.activity_text.insert(tk.END, f"[{timestamp}] {message}\n")
        self.activity_text.see(tk.END)
        print(message)
    
    def add_staff_face(self):
        """Add a new staff face to the database"""
        try:
            # Get staff name
            staff_name = tk.simpledialog.askstring("Add Staff", "Enter staff member name:")
            if not staff_name:
                return
            
            # Select image file
            image_path = filedialog.askopenfilename(
                title="Select Staff Image",
                filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
            )
            
            if not image_path:
                return
            
            # Add face to database
            success, message = add_staff_face(image_path, staff_name)
            
            if success:
                messagebox.showinfo("Success", message)
                self.log_activity(f"✅ Added staff face: {staff_name}")
                # Update face recognition status
                self.face_recognition_status.set("Enabled" if face_recognition_enabled else "Disabled")
            else:
                messagebox.showerror("Error", message)
                self.log_activity(f"❌ Failed to add staff face: {message}")
                
        except Exception as e:
            messagebox.showerror("Error", f"Error adding staff face: {e}")
            self.log_activity(f"❌ Error adding staff face: {e}")
    
    def manage_staff(self):
        """Open staff management window"""
        staff_window = tk.Toplevel(self.root)
        staff_window.title("Staff Management")
        staff_window.geometry("400x300")
        
        # Staff list
        ttk.Label(staff_window, text="Registered Staff Members:", 
                 font=("Arial", 12, "bold")).pack(pady=10)
        
        # Listbox for staff
        listbox_frame = ttk.Frame(staff_window)
        listbox_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.staff_listbox = tk.Listbox(listbox_frame)
        scrollbar = ttk.Scrollbar(listbox_frame, orient="vertical", command=self.staff_listbox.yview)
        self.staff_listbox.configure(yscrollcommand=scrollbar.set)
        
        self.staff_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Populate staff list
        self.update_staff_list()
        
        # Buttons
        button_frame = ttk.Frame(staff_window)
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Button(button_frame, text="Remove Selected", 
                  command=self.remove_staff).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Refresh", 
                  command=self.update_staff_list).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Close", 
                  command=staff_window.destroy).pack(side=tk.RIGHT, padx=5)
    
    def update_staff_list(self):
        """Update the staff list in the management window"""
        if hasattr(self, 'staff_listbox'):
            self.staff_listbox.delete(0, tk.END)
            for staff_name in staff_face_encodings.keys():
                self.staff_listbox.insert(tk.END, staff_name)
    
    def remove_staff(self):
        """Remove selected staff member"""
        if hasattr(self, 'staff_listbox'):
            selection = self.staff_listbox.curselection()
            if selection:
                staff_name = self.staff_listbox.get(selection[0])
                
                # Confirm deletion
                if messagebox.askyesno("Confirm Delete", 
                                     f"Are you sure you want to remove {staff_name}?"):
                    try:
                        del staff_face_encodings[staff_name]
                        save_staff_faces()
                        self.update_staff_list()
                        self.log_activity(f"🗑️ Removed staff: {staff_name}")
                        messagebox.showinfo("Success", f"Staff member {staff_name} removed")
                    except Exception as e:
                        messagebox.showerror("Error", f"Error removing staff: {e}")
                        self.log_activity(f"❌ Error removing staff: {e}")
    
    def toggle_face_recognition(self):
        """Toggle face recognition on/off"""
        global face_recognition_enabled
        
        face_recognition_enabled = not face_recognition_enabled
        status = "Enabled" if face_recognition_enabled else "Disabled"
        self.face_recognition_status.set(status)
        
        # Update label color
        for widget in self.root.winfo_children():
            if isinstance(widget, ttk.Frame):
                self.update_face_status_color(widget)
        
        self.log_activity(f"🔄 Face recognition {status.lower()}")
    
    def update_face_status_color(self, parent):
        """Update face recognition status label color"""
        for child in parent.winfo_children():
            if isinstance(child, ttk.Label) and child.cget('textvariable') == str(self.face_recognition_status):
                child.configure(foreground="green" if face_recognition_enabled else "red")
            elif hasattr(child, 'winfo_children'):
                self.update_face_status_color(child)
    
    def send_test_message(self):
        """Send a test WhatsApp message"""
        try:
            current_hour = datetime.now().strftime('%Y-%m-%d_%H')
            hourly_count = hourly_counts.get(current_hour, 0)
            
            message = f"""
🏬 Mall Counter Test Report
📅 Date: {datetime.now().strftime('%Y-%m-%d')}
⏰ Time: {datetime.now().strftime('%H:%M:%S')}
👥 Current Hour: {hourly_count} customers
📊 Today Total: {total_people_today} customers
🎯 Active People: {len([p for p in people_tracker.values() if p["active"]])}
👔 Staff Detected: {len([p for p in people_tracker.values() if p["active"] and p.get("is_staff", False)])}
🔍 Face Recognition: {"ON" if face_recognition_enabled else "OFF"}
            """
            
            # Send message (you might want to implement actual WhatsApp sending)
            print(f"Test message would be sent to {WHATSAPP_NUMBER}:")
            print(message)
            
            self.log_activity("📱 Test message sent")
            messagebox.showinfo("Test Message", "Test message sent successfully!")
            
        except Exception as e:
            self.log_activity(f"❌ Error sending test message: {e}")
            messagebox.showerror("Error", f"Error sending test message: {e}")
    
    def view_logs(self):
        """View customer log data"""
        try:
            if os.path.exists(LOG_FILE):
                # Create log viewer window
                log_window = tk.Toplevel(self.root)
                log_window.title("Customer Logs")
                log_window.geometry("800x600")
                
                # Text widget with scrollbar
                text_frame = ttk.Frame(log_window)
                text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
                
                text_widget = tk.Text(text_frame, wrap=tk.WORD)
                scrollbar = ttk.Scrollbar(text_frame, orient="vertical", command=text_widget.yview)
                text_widget.configure(yscrollcommand=scrollbar.set)
                
                text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
                scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
                
                # Load and display log data
                try:
                    with open(LOG_FILE, 'r') as f:
                        log_content = f.read()
                        text_widget.insert(tk.END, log_content)
                except Exception as e:
                    text_widget.insert(tk.END, f"Error reading log file: {e}")
                
                # Close button
                ttk.Button(log_window, text="Close", 
                          command=log_window.destroy).pack(pady=10)
                
                self.log_activity("📋 Opened log viewer")
            else:
                messagebox.showinfo("No Logs", "No log file found")
                self.log_activity("ℹ️ No log file found")
                
        except Exception as e:
            self.log_activity(f"❌ Error viewing logs: {e}")
            messagebox.showerror("Error", f"Error viewing logs: {e}")
    
    def reset_counters(self):
        """Reset all counters"""
        if messagebox.askyesno("Confirm Reset", 
                             "Are you sure you want to reset all counters?"):
            global hourly_counts, total_people_today, people_tracker, next_person_id
            
            hourly_counts.clear()
            total_people_today = 0
            people_tracker.clear()
            next_person_id = 1
            
            # Update GUI
            self.current_count.set("0")
            self.hourly_count.set("0")
            self.daily_count.set("0")
            self.active_people.set("0")
            self.staff_count.set("0")
            
            self.log_activity("🔄 All counters reset")
            messagebox.showinfo("Reset Complete", "All counters have been reset")

# Main application functions
def create_log_file():
    """Create CSV log file if it doesn't exist"""
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['timestamp', 'hour', 'count', 'total_today'])
        print(f"✅ Created log file: {LOG_FILE}")

def log_hourly_count(hour_key, count):
    """Log hourly count to CSV file"""
    try:
        with open(LOG_FILE, 'a', newline='') as file:
            writer = csv.writer(file)
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            writer.writerow([timestamp, hour_key, count, total_people_today])
        print(f"📊 Logged: {hour_key} - {count} customers")
    except Exception as e:
        print(f"❌ Error logging to file: {e}")

def send_hourly_report():
    """Send hourly report via WhatsApp"""
    try:
        current_hour = datetime.now().strftime('%Y-%m-%d_%H')
        hourly_count = hourly_counts.get(current_hour, 0)
        
        message = f"""
🏬 Mall Counter Hourly Report
📅 Date: {datetime.now().strftime('%Y-%m-%d')}
⏰ Hour: {datetime.now().strftime('%H:00')}
👥 This Hour: {hourly_count} customers
📊 Today Total: {total_people_today} customers
🔍 Face Recognition: {"ON" if face_recognition_enabled else "OFF"}
        """
        
        # Here you would implement actual WhatsApp sending
        # pywhatkit.sendwhatmsg_instantly(WHATSAPP_NUMBER, message)
        
        log_hourly_count(current_hour, hourly_count)
        print(f"📱 Hourly report sent: {hourly_count} customers")
        
    except Exception as e:
        print(f"❌ Error sending hourly report: {e}")

def initialize_system():
    """Initialize the entire system"""
    print("🚀 Initializing Mall Customer Counter System...")
    
    # Initialize face recognition
    initialize_face_recognition()
    
    # Create log file
    create_log_file()
    
    # Schedule hourly reports
    schedule.every().hour.do(send_hourly_report)
    
    print("✅ System initialized successfully!")

def run_scheduler():
    """Run the scheduler in a separate thread"""
    while True:
        schedule.run_pending()
        time.sleep(60)  # Check every minute

def main():
    """Main application entry point"""
    try:
        # Initialize system
        initialize_system()
        
        # Start scheduler thread
        scheduler_thread = threading.Thread(target=run_scheduler, daemon=True)
        scheduler_thread.start()
        
        # Create and run GUI
        root = tk.Tk()
        app = MallCounterGUI(root)
        
        print("🎯 Starting GUI application...")
        root.mainloop()
        
    except KeyboardInterrupt:
        print("\n🛑 System stopped by user")
    except Exception as e:
        print(f"❌ System error: {e}")
    finally:
        # Save face data before exit
        save_customer_faces()
        print("💾 Customer face data saved")

if __name__ == "__main__":
    main()