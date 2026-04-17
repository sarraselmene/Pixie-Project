from collections import deque
import numpy as np

def calculate_iou(box1, box2):
    """
    Calculate IoU between two bounding boxes.
    Boxes are in format: [x1, y1, x2, y2]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    if inter_area == 0:
        return 0.0

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    iou = inter_area / float(box1_area + box2_area - inter_area)
    return iou

class HoldingBuffer:
    """
    Layer 5: Re-entry buffer.
    Tracks disappeared track_ids and allows them to be resurrected
    if a new track appears nearby within the hold period.
    """
    def __init__(self, hold_frames, iou_threshold):
        self.hold_frames = hold_frames
        self.iou_threshold = iou_threshold
        # dict: old_track_id -> {"bbox": [x1,y1,x2,y2], "frame_disappeared": int}
        self.disappeared_tracks = {}

    def update_disappeared(self, active_track_ids, previous_frame_tracking_state, current_frame):
        """
        Record any track that was active last frame but is not active this frame.
        Also prune out tracks that have been disappeared for > hold_frames.
        """
        # Find who disappeared
        for tid, data in previous_frame_tracking_state.items():
            if tid not in active_track_ids:
                # They just disappeared, add to buffer
                self.disappeared_tracks[tid] = {
                    "bbox": data["bbox"],
                    "frame_disappeared": current_frame,
                    "velocity_xy": data.get("velocity_xy", (0.0, 0.0))
                }

        # Prune old tracks
        stale_tids = []
        for tid, info in self.disappeared_tracks.items():
            if (current_frame - info["frame_disappeared"]) > self.hold_frames:
                stale_tids.append(tid)
        
        for tid in stale_tids:
            del self.disappeared_tracks[tid]

    def check_resurrection(self, new_track_bbox, current_frame):
        """
        Check if a newly spawned track's bbox overlaps recently disappeared tracks.
        Returns the original track_id if successful, else None.
        """
        best_iou = 0.0
        best_tid = None

        for tid, info in self.disappeared_tracks.items():
            frames_gone = current_frame - info["frame_disappeared"]
            vx, vy = info.get("velocity_xy", (0.0, 0.0))

            predicted_bbox = [
                info["bbox"][0] + vx * frames_gone,
                info["bbox"][1] + vy * frames_gone,
                info["bbox"][2] + vx * frames_gone,
                info["bbox"][3] + vy * frames_gone,
            ]
            
            iou = calculate_iou(new_track_bbox, predicted_bbox)
            if iou > best_iou:
                best_iou = iou
                best_tid = tid

        if best_iou > self.iou_threshold:
            # We have a match! Remove from buffer (it's active again)
            del self.disappeared_tracks[best_tid]
            return best_tid
        
        return None
