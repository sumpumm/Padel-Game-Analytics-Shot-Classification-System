import cv2
from ultralytics import YOLO

class PlayerTracker:
    def __init__(self, model_path, custom_tracker_path):
        self.model = YOLO(model_path)
        self.custom_tracker = custom_tracker_path

    #this function extracts information from a single frame 
    def track_frame(self, frame):
        results = self.model.track(frame, persist= True,  tracker=self.custom_tracker)[0]
        class_names = results.names
        player_dict={} # key: player_id, value: bounding box coordinates ie. xyxy
        for box in results.boxes:
            track_id = int(box.id.tolist()[0])
            result = box.xyxy.tolist()[0]
            class_id = box.cls.tolist()[0]
            #detected class name
            class_name = class_names[class_id]
            if class_name == "person":
                player_dict[track_id]=result
        return player_dict
    
    #this function takes the video(collection of frames) and processes them one by one
    def track_frames(self, frames):
        player_detections = []
        for frame in frames:
            player_dict = self.track_frame(frame)
            player_detections.append(player_dict)
        return player_detections
    
    def draw_bbox(self, video_frames, player_detections):
        out_video_frames=[]
        for frame, player_dict in zip(video_frames,player_detections):
            for track_id, bbox in player_dict.items():
                x1,y1,x2,y2 = bbox
                cv2.putText(frame, f"Player ID: {track_id}",(int(x1), int(y1) -10),cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
                cv2.rectangle(frame,(int(x1), int(y1)), (int(x2), int(y2)), (0,0,255), 2)
            out_video_frames.append(frame)
        return out_video_frames
