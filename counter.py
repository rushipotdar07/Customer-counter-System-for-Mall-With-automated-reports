# # counter.py
# import cv2
# from ultralytics import YOLO  # if using YOLOv8

# def count_people_from_frame(frame):
#     model = YOLO("yolov8n.pt")  # Lightweight version
#     results = model(frame)
#     people = [obj for obj in results[0].boxes.data if int(obj[5]) == 0]  # Class 0 is 'person'
#     return len(people)
