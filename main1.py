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
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import numpy as np
import math

# Configuration
WHATSAPP_NUMBER = '+919156034155'  
LOG_FILE = 'customer_log.csv'
CAMERA_INDEX = 0  
RECOUNT_INTERVAL = 3600  


hourly_counts = defaultdict(int)
current_hour = None
detection_running = False
total_people_today = 0
current_frame = None
gui_running = False

# People tracking variables
people_tracker = {}
next_person_id = 1

# Load YOLOv8 model
try:
    model = YOLO('yolov8n.pt')
    print("✅ YOLO model loaded successfully")
except Exception as e:
    print(f"❌ Error loading YOLO model: {e}")
    exit(1)

def calculate_distance(p1, p2):
    """Calculate Euclidean distance between two points"""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def get_center_point(box):
    """Get center point of bounding box"""
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)

def track_people(detections):
    """Track people and count new entries based on time intervals"""
    global people_tracker, next_person_id
    
    current_detections = []
    new_people_count = 0
    current_time = time.time()
    
    # Process current detections
    for detection in detections:
        center = get_center_point(detection)
        current_detections.append({
            'center': center,
            'box': detection,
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
                    if distance < 100 and distance < best_distance:  # 100 pixel threshold
                        best_distance = distance
                        best_match = detection
            
            if best_match:
                best_match['matched'] = True
                best_match['person_id'] = person_id
                
                # Update person's position and last seen time
                people_tracker[person_id]['last_position'] = best_match['center']
                people_tracker[person_id]['last_seen'] = current_time
                
                # Check if enough time has passed since last count (1 hour)
                time_since_last_count = current_time - person_data.get('last_counted', 0)
                if time_since_last_count >= RECOUNT_INTERVAL:
                    new_people_count += 1
                    people_tracker[person_id]['last_counted'] = current_time
                    people_tracker[person_id]['total_counts'] = person_data.get('total_counts', 0) + 1
            else:
                # Person not found in current frame
                people_tracker[person_id]['active'] = False
    
    # Add new detections as new people
    for detection in current_detections:
        if not detection['matched']:
            people_tracker[next_person_id] = {
                'last_position': detection['center'],
                'last_seen': current_time,
                'last_counted': current_time,  # Count immediately when first detected
                'active': True,
                'total_counts': 1
            }
            detection['person_id'] = next_person_id
            next_person_id += 1
            new_people_count += 1  # Count new person immediately
    
    # Clean up old inactive people (not seen for 30 seconds)
    inactive_people = [pid for pid, data in people_tracker.items() 
                      if not data['active'] and current_time - data['last_seen'] > 30]
    
    for pid in inactive_people:
        del people_tracker[pid]
    
    return new_people_count, current_detections

class MallCounterGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Take IT Mall Customer Counter System")
        self.root.geometry("1200x800")
        
        # Variables
        self.current_count = tk.StringVar(value="0")
        self.hourly_count = tk.StringVar(value="0")
        self.daily_count = tk.StringVar(value="0")
        self.active_people = tk.StringVar(value="0")
        self.status = tk.StringVar(value="Stopped")
        
        self.setup_gui()
        
    def setup_gui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = ttk.Label(main_frame, text="Mall Customer Counter System", 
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
        
        # Active people
        ttk.Label(control_frame, text="Active People:").grid(row=1, column=0, sticky=tk.W, pady=5)
        ttk.Label(control_frame, textvariable=self.active_people, 
                 font=("Arial", 12, "bold"), foreground="purple").grid(row=1, column=1, sticky=tk.W, pady=5)
        
        # Current count
        ttk.Label(control_frame, text="New People:").grid(row=2, column=0, sticky=tk.W, pady=5)
        ttk.Label(control_frame, textvariable=self.current_count, 
                 font=("Arial", 12, "bold"), foreground="blue").grid(row=2, column=1, sticky=tk.W, pady=5)
        
        # Hourly count
        ttk.Label(control_frame, text="This Hour:").grid(row=3, column=0, sticky=tk.W, pady=5)
        ttk.Label(control_frame, textvariable=self.hourly_count, 
                 font=("Arial", 12, "bold"), foreground="green").grid(row=3, column=1, sticky=tk.W, pady=5)
        
        # Daily count
        ttk.Label(control_frame, text="Today Total:").grid(row=4, column=0, sticky=tk.W, pady=5)
        ttk.Label(control_frame, textvariable=self.daily_count, 
                 font=("Arial", 12, "bold"), foreground="red").grid(row=4, column=1, sticky=tk.W, pady=5)
        
        # Buttons
        ttk.Separator(control_frame, orient='horizontal').grid(row=5, column=0, columnspan=2, 
                                                              sticky=(tk.W, tk.E), pady=10)
        
        self.start_button = ttk.Button(control_frame, text="Start Detection", 
                                      command=self.start_detection)
        self.start_button.grid(row=6, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        self.stop_button = ttk.Button(control_frame, text="Stop Detection", 
                                     command=self.stop_detection, state="disabled")
        self.stop_button.grid(row=7, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Button(control_frame, text="Send Test Message", 
                  command=self.send_test_message).grid(row=8, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Button(control_frame, text="Setup WhatsApp", 
                  command=self.setup_whatsapp_help).grid(row=9, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Button(control_frame, text="View Logs", 
                  command=self.view_logs).grid(row=10, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Button(control_frame, text="Reset Counters", 
                  command=self.reset_counters).grid(row=11, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        # Settings info
        settings_frame = ttk.LabelFrame(control_frame, text="Settings", padding="5")
        settings_frame.grid(row=12, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        ttk.Label(settings_frame, text=f"Recount Interval: {RECOUNT_INTERVAL//60} minutes", 
                 font=("Arial", 8)).pack()
        ttk.Label(settings_frame, text="People are recounted after this interval", 
                 font=("Arial", 8), foreground="gray").pack()
        
        # Recent activity
        activity_frame = ttk.LabelFrame(main_frame, text="Recent Activity", padding="10")
        activity_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), 
                           pady=(10, 0))
        
        self.activity_text = tk.Text(activity_frame, height=8, width=80)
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
        
        self.log_activity("✅ Detection started")
        
    def stop_detection(self):
        global detection_running, gui_running
        detection_running = False
        gui_running = False
        self.status.set("Stopped")
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        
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
                
                # Process every 5th frame for detection
                frame_count += 1
                new_people_count = 0
                
                if frame_count % 5 == 0:
                    # Run YOLO detection
                    results = model(frame)
                    
                    # Extract person detections
                    person_detections = []
                    if results[0].boxes is not None:
                        for box in results[0].boxes.data:
                            if int(box[5]) == 0:  # Person class
                                person_detections.append(box[:4].tolist())
                    
                    # Track people and count new entries
                    new_people_count, tracked_detections = track_people(person_detections)
                    
                    # Draw rectangles and tracking info
                    for detection in tracked_detections:
                        x1, y1, x2, y2 = map(int, detection['box'])
                        person_id = detection['person_id']
                        
                        # Get person info
                        person_info = people_tracker.get(person_id, {})
                        total_counts = person_info.get('total_counts', 0)
                        
                        # Color based on how many times counted
                        if total_counts == 0:
                            color = (128, 128, 128)  # Gray for not counted
                            label = f'Person {person_id}'
                        elif total_counts == 1:
                            color = (0, 255, 0)  # Green for counted once
                            label = f'Person {person_id} ✓'
                        else:
                            color = (0, 165, 255)  # Orange for counted multiple times
                            label = f'Person {person_id} ✓×{total_counts}'
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, label, (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    # Update counts
                    if new_people_count > 0:
                        now = datetime.now()
                        hour_key = now.strftime('%Y-%m-%d_%H')
                        hourly_counts[hour_key] += new_people_count
                        total_people_today += new_people_count
                        
                        self.log_activity(f"👥 {new_people_count} people counted")
                    
                    # Update GUI variables
                    self.current_count.set(str(new_people_count))
                    now = datetime.now()
                    hour_key = now.strftime('%Y-%m-%d_%H')
                    self.hourly_count.set(str(hourly_counts[hour_key]))
                    self.daily_count.set(str(total_people_today))
                    
                    # Update active people count
                    active_count = len([p for p in people_tracker.values() if p["active"]])
                    self.active_people.set(str(active_count))
                
                # Add timestamp and info to frame
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                cv2.putText(frame, f'Time: {timestamp}', (10, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                active_count = len([p for p in people_tracker.values() if p["active"]])
                cv2.putText(frame, f'Active People: {active_count}', 
                          (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                cv2.putText(frame, f'Recount Interval: {RECOUNT_INTERVAL//60}min', 
                          (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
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
        
    def send_test_message(self):
        def send_message_thread():
            try:
                message = f"🧪 Test message from Mall Counter System\n📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n✅ System is working!"
                
                # Show status in GUI
                self.log_activity("📱 Attempting to send test message...")
                
                # Try to send message
                success = send_whatsapp_message(message)
                
                if success:
                    self.log_activity("✅ Test message sent successfully!")
                else:
                    self.log_activity("❌ Failed to send test message. Check troubleshooting steps.")
                    
            except Exception as e:
                self.log_activity(f"❌ Error sending test message: {e}")
        
        # Run in separate thread to avoid GUI freezing
        threading.Thread(target=send_message_thread, daemon=True).start()
            
    def view_logs(self):
        try:
            if not os.path.exists(LOG_FILE):
                messagebox.showinfo("Info", "No log file found")
                return
                
            # Read CSV file
            try:
                df = pd.read_csv(LOG_FILE)
                if df.empty:
                    messagebox.showinfo("Info", "Log file is empty")
                    return
            except Exception as e:
                messagebox.showerror("Error", f"Failed to read log file: {e}")
                return
            
            # Create log window
            log_window = tk.Toplevel(self.root)
            log_window.title("Customer Logs")
            log_window.geometry("800x600")
            
            # Create main frame
            main_frame = ttk.Frame(log_window, padding="10")
            main_frame.pack(fill="both", expand=True)
            
            # Create treeview with scrollbars
            tree_frame = ttk.Frame(main_frame)
            tree_frame.pack(fill="both", expand=True)
            
            # Create treeview
            columns = list(df.columns)
            tree = ttk.Treeview(tree_frame, columns=columns, show='headings', height=15)
            
            # Configure columns
            for col in columns:
                tree.heading(col, text=col)
                tree.column(col, width=150, anchor='center')
            
            # Add scrollbars
            v_scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
            h_scrollbar = ttk.Scrollbar(tree_frame, orient="horizontal", command=tree.xview)
            tree.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)
            
            # Pack everything
            tree.pack(side="left", fill="both", expand=True)
            v_scrollbar.pack(side="right", fill="y")
            h_scrollbar.pack(side="bottom", fill="x")
            
            # Insert data
            for index, row in df.iterrows():
                tree.insert('', 'end', values=list(row))
            
            # Add summary label
            summary_label = ttk.Label(main_frame, 
                                    text=f"Total records: {len(df)} | Total people counted: {df['Total_Count'].sum() if 'Total_Count' in df.columns else 'N/A'}")
            summary_label.pack(pady=(10, 0))
            
            self.log_activity("📊 Logs displayed")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to view logs: {e}")
            self.log_activity(f"❌ Error viewing logs: {e}")
    
    def reset_counters(self):
        global hourly_counts, total_people_today, people_tracker
        
        result = messagebox.askyesno("Reset Counters", "Are you sure you want to reset all counters?")
        if result:
            hourly_counts.clear()
            total_people_today = 0
            people_tracker.clear()
            
            self.current_count.set("0")
            self.hourly_count.set("0")
            self.daily_count.set("0")
            self.active_people.set("0")
            
            self.log_activity("🔄 Counters reset")
    
    def setup_whatsapp_help(self):
        help_text = f"""
        WhatsApp Setup Instructions:
        
        1. Make sure you're logged into WhatsApp Web in your default browser
        2. Go to https://web.whatsapp.com and scan QR code
        3. Keep WhatsApp Web tab open (don't close it)
        4. Make sure your phone number in the code is correct
        5. Don't use the computer when sending messages
        
        Troubleshooting:
        - If message fails, try logging out and back into WhatsApp Web
        - Make sure your internet connection is stable
        - Close other browser tabs that might interfere
        - Try restarting your browser
        - Check if WhatsApp is blocked by antivirus/firewall
        
        Current Number: {WHATSAPP_NUMBER}
        Current Recount Interval: {RECOUNT_INTERVAL//60} minutes
        (Change in code if needed)
        """
        
        messagebox.showinfo("WhatsApp Setup Help", help_text)
        self.log_activity("ℹ️ WhatsApp setup help displayed")

# Initialize CSV file with headers
def initialize_csv():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Date', 'Time_Slot', 'Total_Count'])
        print("✅ CSV file initialized")

# Log hourly count
def log_hourly_count():
    global hourly_counts
    
    now = datetime.now()
    current_hour = now.hour
    yesterday_hour = now - timedelta(hours=1)
    
    date_str = yesterday_hour.strftime('%Y-%m-%d')
    hour_key = yesterday_hour.strftime('%Y-%m-%d_%H')
    time_slot = f"{yesterday_hour.hour:02d}:00-{current_hour:02d}:00"
    
    count = hourly_counts.get(hour_key, 0)
    
    try:
        with open(LOG_FILE, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([date_str, time_slot, count])
        print(f"📝 Logged {count} people for {time_slot}")
    except Exception as e:
        print(f"❌ Error logging data: {e}")

def send_whatsapp_message(message):
    try:
        print("📱 Attempting to send WhatsApp message...")
        
        # Method 1: Try instant messaging with longer wait time
        try:
            pywhatkit.sendwhatmsg_instantly(
                WHATSAPP_NUMBER, 
                message, 
                wait_time=20,  # Increased wait time
                tab_close=True,
                close_time=10  # Keep tab open longer
            )
            print("✅ WhatsApp message sent instantly")
            return True
            
        except Exception as e1:
            print(f"❌ Instant messaging failed: {e1}")
            
            # Method 2: Try scheduled messaging (2 minutes from now)
            try:
                now = datetime.now()
                send_time = now + timedelta(minutes=2)
                hour = send_time.hour
                minute = send_time.minute
                
                print(f"📅 Scheduling message for {hour:02d}:{minute:02d}")
                
                pywhatkit.sendwhatmsg(
                    WHATSAPP_NUMBER, 
                    message, 
                    hour, 
                    minute,
                    wait_time=20,  # Increased wait time
                    tab_close=True,
                    close_time=10
                )
                print("✅ WhatsApp message scheduled successfully")
                return True
                
            except Exception as e2:
                print(f"❌ Scheduled messaging failed: {e2}")
                
                # Method 3: Try with even longer delay
                try:
                    now = datetime.now()
                    send_time = now + timedelta(minutes=3)
                    hour = send_time.hour
                    minute = send_time.minute
                    
                    print(f"📅 Final attempt - scheduling for {hour:02d}:{minute:02d}")
                    
                    pywhatkit.sendwhatmsg(
                        WHATSAPP_NUMBER, 
                        message, 
                        hour, 
                        minute,
                        wait_time=30,  # Even longer wait
                        tab_close=False,  # Don't close tab
                        close_time=0
                    )
                    print("✅ WhatsApp message scheduled (final attempt)")
                    return True
                    
                except Exception as e3:
                    print(f"❌ All WhatsApp methods failed: {e3}")
                    return False
                    
    except Exception as e:
        print(f"❌ Critical error in WhatsApp messaging: {e}")
        return False

# Hourly report
def hourly_report():
    global hourly_counts
    
    now = datetime.now()
    prev_hour = now - timedelta(hours=1)
    hour_key = prev_hour.strftime('%Y-%m-%d_%H')
    
    count = hourly_counts.get(hour_key, 0)
    time_slot = f"{prev_hour.hour:02d}:00-{now.hour:02d}:00"
    
    message = f"🏬 Mall Customer Report\n📅 {prev_hour.strftime('%Y-%m-%d')}\n⏰ {time_slot}\n👥 {count} people detected"
    
    log_hourly_count()
    threading.Thread(target=send_whatsapp_message, args=(message,), daemon=True).start()

# Daily summary
def daily_summary():
    global hourly_counts, total_people_today
    
    try:
        today = datetime.now().strftime('%Y-%m-%d')
        
        today_total = 0
        hourly_breakdown = []
        
        for hour in range(24):
            hour_key = f"{today}_{hour:02d}"
            hour_count = hourly_counts.get(hour_key, 0)
            today_total += hour_count
            
            if hour_count > 0:
                time_slot = f"{hour:02d}:00-{(hour+1)%24:02d}:00"
                hourly_breakdown.append(f"{time_slot}: {hour_count} people")
        
        # Find peak hour
        peak_hour_key = max(hourly_counts.keys(), 
                           key=lambda k: hourly_counts[k] if k.startswith(today) else 0,
                           default="")
        
        peak_hour = "N/A"
        if peak_hour_key:
            peak_hour_num = int(peak_hour_key.split('_')[1])
            peak_hour = f"{peak_hour_num:02d}:00-{(peak_hour_num+1)%24:02d}:00"
        
        message = f"📊 Daily Summary ({today})\n\n"
        message += f"🔢 Total customers: {today_total}\n"
        
        if len(hourly_breakdown) > 0:
            avg_count = today_total / len(hourly_breakdown)
            message += f"📈 Average per active hour: {avg_count:.1f}\n"
            message += f"⏰ Peak hour: {peak_hour}\n\n"
            message += "📝 Hourly breakdown:\n"
            message += "\n".join(hourly_breakdown[:15])
        else:
            message += "No activity recorded today."
        
        threading.Thread(target=send_whatsapp_message, args=(message,), daemon=True).start()
        print("📊 Daily summary sent")
        
        total_people_today = 0
        
    except Exception as e:
        print(f"❌ Error generating daily summary: {e}")

# Setup scheduler
def setup_schedule():
    schedule.every().hour.at(":05").do(hourly_report)
    schedule.every().day.at("22:00").do(daily_summary)
    
    print("⏰ Scheduler configured:")
    print("   - Hourly reports: Every hour at :37")
    print("   - Daily summary: Every day at 22:00")

# Scheduler thread
def scheduler_thread():
    while True:
        schedule.run_pending()
        time.sleep(30)

# Main function
def main():
    print("🏬 Mall Customer Counter with GUI Starting...")
    print("="*50)
    
    # Initialize
    initialize_csv()
    setup_schedule()
    
    # Start scheduler in background
    scheduler = threading.Thread(target=scheduler_thread, daemon=True)
    scheduler.start()
    
    # Create and run GUI
    root = tk.Tk()
    app = MallCounterGUI(root)
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\n🛑 Stopping system...")
    finally:
        global detection_running, gui_running
        detection_running = False
        gui_running = False
        print("👋 System shutdown complete")

if __name__ == "__main__":
    main()