import cv2
from ultralytics import YOLO

class BallTracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    #this function extracts information from a single frame 
    def track_frame(self, frame):
        results = self.model.predict(frame, conf=0.2)[0]
        ball_dict={} # key: ball_id, value: bounding box coordinates ie. xyxy
        for box in results.boxes:
            result = box.xyxy.tolist()[0]
            ball_dict[1]=result
        return ball_dict
    
    #this function takes the video(collection of frames) and processes them one by one
    def track_frames(self, frames):
        ball_detections = []
        for frame in frames:
            ball_dict = self.track_frame(frame)
            ball_detections.append(ball_dict)
        return ball_detections
    
    def draw_bbox(self, video_frames, ball_detections):
        out_video_frames=[]
        for frame, ball_dict in zip(video_frames,ball_detections):
            for track_id, bbox in ball_dict.items():
                x1,y1,x2,y2 = bbox
                cv2.putText(frame, f"Ball ID: {track_id}",(int(x1), int(y1) -10),cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
                cv2.rectangle(frame,(int(x1), int(y1)), (int(x2), int(y2)), (0,0,255), 2)
            out_video_frames.append(frame)
        return out_video_frames
