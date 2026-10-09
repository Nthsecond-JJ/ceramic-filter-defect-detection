"""视频推理入口：YOLO11 + 可选多帧确认，输出视频及逐帧统计。"""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
from src.temporal import TemporalFilter, KEEP_CONF, START_CONF, NMS_IOU

ROOT = Path(__file__).resolve().parent

def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, default=ROOT/'weights/missing-best.pt')
    p.add_argument('--source', type=Path, default=ROOT/'examples/input.mp4')
    p.add_argument('--output', type=Path, default=ROOT/'outputs')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device', default=None, help='cpu 或 GPU 编号，例如 0')
    p.add_argument('--no-temporal', action='store_true', help='单帧基线，使用 0.45 阈值')
    p.add_argument('--max-frames', type=int, default=0, help='0 为处理完整视频；正整数用于快速验证')
    return p

def main():
    args=parser().parse_args()
    if args.imgsz<1 or args.max_frames<0:
        raise ValueError('imgsz 必须为正数，max-frames 不能为负数。')
    if not args.weights.is_file() or not args.source.is_file():
        raise FileNotFoundError('请检查 --weights 模型路径和 --source 视频路径。')
    import cv2
    from ultralytics import YOLO
    model=YOLO(str(args.weights))
    # 每次生成独立目录，避免覆盖上一次的实验。
    output=args.output/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    cap=cv2.VideoCapture(str(args.source))
    writer=None
    frames=0
    expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video=output/'prediction.mp4'
    temporal=TemporalFilter()
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps<=0:
            raise RuntimeError('无法读取输入视频或帧率。')
        with (output/'frame_stats.csv').open('w',newline='',encoding='utf-8') as handle:
            stats=csv.writer(handle)
            stats.writerow(['frame','time_seconds','candidate_boxes','displayed_boxes'])
            while args.max_frames==0 or frames<args.max_frames:
                ok,frame=cap.read()
                if not ok:
                    break
                if writer is None:
                    h,w=frame.shape[:2]
                    # OpenCV 的 mp4v 便于本地保存；GitHub 展示素材另行转为 H.264。
                    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
                    if not writer.isOpened():
                        raise RuntimeError('视频编码器初始化失败。')
                result=model.predict(frame,imgsz=args.imgsz,conf=START_CONF if args.no_temporal else KEEP_CONF,
                                     iou=NMS_IOU,device=args.device,verbose=False,save=False)[0]
                raw=len(result.boxes)
                if not args.no_temporal:
                    keep=temporal.update(result.boxes.data.detach().cpu().tolist())
                    result.update(boxes=result.boxes.data[keep])
                writer.write(result.plot(line_width=2))
                stats.writerow([frames,round(frames/fps,6),raw,len(result.boxes)])
                frames+=1
                if frames%100==0:
                    print(f'Processed {frames} frames',flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if not frames:
        raise RuntimeError('没有成功处理任何帧。')
    if expected>0 and frames != (min(expected,args.max_frames) if args.max_frames else expected):
        raise RuntimeError(f'输入视频未完整处理：{frames}/{expected}。')
    check=cv2.VideoCapture(str(video)); decoded=0
    while check.read()[0]:
        decoded+=1
    check.release()
    if decoded!=frames:
        raise RuntimeError(f'输出视频完整性检查失败：{decoded}/{frames}。')
    record={**vars(args),'frames':frames,'decoded_frames':decoded,'fps':fps,
            'classes':model.names,'video':video.name,'audio':'not included'}
    (output/'run.json').write_text(json.dumps(record,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
    print(f'Completed: {video} ({frames} frames; decode verified)')

if __name__=='__main__':
    main()
