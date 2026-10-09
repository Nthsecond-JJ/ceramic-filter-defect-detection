"""按类别和 IoU 关联目标的多帧确认器，只返回当前帧真实检出的框。"""
from collections import deque

START_CONF = 0.45
KEEP_CONF = 0.30
NMS_IOU = 0.30
MATCH_IOU = 0.20
WINDOW = 6
MIN_HITS = 3
MAX_MISSES = 5
MAX_WEAK_FRAMES = 8
IMGSZ = 640

def box_iou(a, b):
    """计算两个 xyxy 框的交并比。"""

    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    return intersection / max(area_a + area_b - intersection, 1e-9)


class TemporalFilter:
    """筛选当前帧真实检测框，不补画旧框；每个视频重新建立记录。"""

    def __init__(self):
        self.tracks = []

    def update(self, boxes):
        # boxes 每行：
        # [左上x, 左上y, 右下x, 右下y, 置信度, 类别编号]
        #
        # votes：最近 WINDOW 帧的高分命中记录，1 为命中，0 为未命中。
        # misses：连续没有匹配到目标的帧数。
        # weak_frames：连续没有高分匹配的帧数。
        # confirmed：是否已经通过多帧确认。

        self.tracks = [
            t for t in self.tracks
            if t["misses"] <= MAX_MISSES
        ]

        # 先假定当前帧没有命中。
        # 后面如果成功匹配，再更新对应的计数和票数。
        for track in self.tracks:
            track["votes"].append(0)
            track["misses"] += 1
            track["weak_frames"] += 1

        used_tracks = set()
        used_boxes = set()
        keep = []

        # 分两轮匹配：
        # 第一轮匹配高分框；第二轮匹配低分框。
        # 避免低分框先占用高分框需要的目标记录。
        for high_pass in (True, False):
            if not high_pass:
                # 先完成本帧高分匹配，再检查低分延续是否超时。
                # 高分成功匹配时，weak_frames 已经被清零。
                # 这样就不会在高分刚恢复时，先撤销确认造成额外闪断。
                for track in self.tracks:
                    if track["weak_frames"] > MAX_WEAK_FRAMES:
                        track["confirmed"] = False
                        track["votes"].clear()
                        track["votes"].append(0)

            candidates = []

            for ti, track in enumerate(self.tracks):
                if ti in used_tracks:
                    continue

                # 未确认的候选目标，不允许用低分框移动位置或续命。
                if not high_pass and not track["confirmed"]:
                    continue

                for di, box in enumerate(boxes):
                    if di in used_boxes:
                        continue

                    if int(box[5]) != track["class_id"]:
                        continue

                    if high_pass:
                        eligible = box[4] >= START_CONF
                    else:
                        eligible = KEEP_CONF <= box[4] < START_CONF

                    if not eligible:
                        continue

                    overlap = box_iou(track["box"], box)

                    if overlap >= MATCH_IOU:
                        candidates.append((overlap, ti, di))

            # 优先匹配重叠程度更高的框。
            # 同一个目标记录、同一个检测框，每帧都只能使用一次。
            for _, ti, di in sorted(candidates, reverse=True):
                if ti in used_tracks or di in used_boxes:
                    continue

                used_tracks.add(ti)
                used_boxes.add(di)

                track = self.tracks[ti]
                box = boxes[di]

                track["box"] = box[:4]
                track["misses"] = 0
                track["votes"][-1] = int(high_pass)

                if high_pass:
                    track["weak_frames"] = 0

                if sum(track["votes"]) >= MIN_HITS:
                    track["confirmed"] = True

                if track["confirmed"]:
                    keep.append(di)

        # 没有匹配到旧记录的高分框，建立新的候选目标。
        # 单独出现的低分框不能建立候选目标。
        for di, box in enumerate(boxes):
            if di not in used_boxes and box[4] >= START_CONF:
                self.tracks.append({
                    "box": box[:4],
                    "class_id": int(box[5]),
                    "votes": deque([1], maxlen=WINDOW),
                    "misses": 0,
                    "weak_frames": 0,
                    "confirmed": MIN_HITS <= 1,
                })

                if MIN_HITS <= 1:
                    keep.append(di)

        # 清除超过失联期限的记录。
        self.tracks = [
            t for t in self.tracks
            if t["misses"] <= MAX_MISSES
        ]

        # 返回当前帧允许显示的检测框编号。
        return sorted(keep)
