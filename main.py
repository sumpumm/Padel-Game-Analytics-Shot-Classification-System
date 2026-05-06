from utils import read_video,save_video
from trackers import PlayerTracker,BallTracker

input_video_path="data/infernce_sample_video.mp4"

video_frames=read_video(input_video_path)

#first detect Players
player_tracker=PlayerTracker(model_path="yolo11n.pt",custom_tracker_path="models/custom_tracker.yaml")
player_detections= player_tracker.track_frames(video_frames)

#now ball detection
ball_tracker = BallTracker(model_path="models/ball_detector/best.pt")
ball_detections = ball_tracker.track_frames(video_frames)

#draw bounding boxes
out_video_frames = player_tracker.draw_bbox(video_frames,player_detections)
out_video_frames = ball_tracker.draw_bbox(out_video_frames,ball_detections)

save_video(out_video_frames, "outputs/output.avi")