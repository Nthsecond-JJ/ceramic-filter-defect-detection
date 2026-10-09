"""基于 YOLO11 预训练权重训练自定义缺损数据集。"""
import argparse
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True,help='本机数据集 YAML')
    p.add_argument('--model',default='yolo11l.pt')
    p.add_argument('--epochs',type=int,default=500)
    p.add_argument('--batch',type=int,default=-1)
    p.add_argument('--device',default=None)
    args=p.parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(args.data)
    from ultralytics import YOLO
    YOLO(args.model).train(data=str(args.data.resolve()),epochs=args.epochs,imgsz=640,
                          batch=args.batch,device=args.device,cache=False,workers=1,
                          seed=0,patience=100,project='outputs/train',name='missing',exist_ok=False)

if __name__=='__main__':
    main()
