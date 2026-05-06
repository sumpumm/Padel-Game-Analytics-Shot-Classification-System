import cv2

def read_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames=[]
    while True:
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
        else:
            break
    cap.release()
    return frames

def save_video(out_video_frames, output_path):
    #fourcc is 4 byte code to specify video coded
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')

    #parameters : output path, codec, fps, width, height 
    out = cv2.VideoWriter(output_path, fourcc, 24, (out_video_frames[0].shape[1], out_video_frames[0].shape[0]))
    for frame in out_video_frames:
        out.write(frame)
    out.release()


