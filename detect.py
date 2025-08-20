import argparse
import time
from pathlib import Path

import cv2
import torch
import torch.backends.cudnn as cudnn
from numpy import random

from models.experimental import attempt_load
from utils.datasets import LoadStreams, LoadImages
from utils.general import check_img_size, check_requirements, check_imshow, non_max_suppression, apply_classifier, \
    scale_coords, xyxy2xywh, strip_optimizer, set_logging, increment_path
from utils.plots import plot_one_box
from utils.torch_utils import select_device, load_classifier, time_synchronized, TracedModel


def load_model(weights, device, imgsz, trace):
    model = attempt_load(weights, map_location=device)
    stride = int(model.stride.max())
    imgsz = check_img_size(imgsz, s=stride)
    if trace:
        model = TracedModel(model, device, imgsz)
    if device.type != 'cpu':
        model.half()
    return model, stride, imgsz

def setup_dataloader(source, imgsz, stride, webcam):
    if webcam:
        check_imshow()
        cudnn.benchmark = True
        dataset = LoadStreams(source, img_size=imgsz, stride=stride)
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride)
    return dataset

def get_names_colors(model):
    names = model.module.names if hasattr(model, 'module') else model.names
    rng = random.default_rng(seed=42)
    colors = [rng.integers(0, 256, size=3).tolist() for _ in names]
    return names, colors

def save_detection_txt(det, gn, txt_path, opt):
    for *xyxy, conf, cls in reversed(det):
        xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()
        line = (cls, *xywh, conf) if opt.save_conf else (cls, *xywh)
        with open(txt_path + '.txt', 'a') as f:
            f.write(('%g ' * len(line)).rstrip() % line + '\n')

def draw_detection_boxes(det, im0, names, colors):
    for *xyxy, conf, cls in reversed(det):
        label = f'{names[int(cls)]} {conf:.2f}'
        plot_one_box(xyxy, im0, label=label, color=colors[int(cls)], line_thickness=1)

def process_detections(det, img, im0, names, colors, save_txt, save_img, view_img, txt_path, gn, opt):
    s = ''
    if len(det):
        det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()
        for c in det[:, -1].unique():
            n = (det[:, -1] == c).sum()
            s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "
        if save_txt:
            save_detection_txt(det, gn, txt_path, opt)
        if save_img or view_img:
            draw_detection_boxes(det, im0, names, colors)
    return s

def save_results(dataset, save_path, im0, vid_path, vid_writer, vid_cap):
    if dataset.mode == 'image':
        cv2.imwrite(save_path, im0)
        print(f" The image with the result is saved in: {save_path}")
    else:
        if vid_path != save_path:
            vid_path = save_path
            if isinstance(vid_writer, cv2.VideoWriter):
                vid_writer.release()
            if vid_cap:
                fps = vid_cap.get(cv2.CAP_PROP_FPS)
                w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            else:
                fps, w, h = 30, im0.shape[1], im0.shape[0]
                save_path += '.mp4'
            vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        vid_writer.write(im0)
    return vid_path, vid_writer

def setup_detection_env(opt):
    source, weights, view_img, save_txt, imgsz, trace = opt.source, opt.weights, opt.view_img, opt.save_txt, opt.img_size, not opt.no_trace
    save_img_flag = not opt.nosave and not source.endswith('.txt')
    webcam = source.isnumeric() or source.endswith('.txt') or source.lower().startswith(
        ('rtsp://', 'rtmp://', 'http://', 'https://'))
    save_dir = Path(increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok))
    (save_dir / 'labels' if save_txt else save_dir).mkdir(parents=True, exist_ok=True)
    set_logging()
    device = select_device(opt.device)
    half = device.type != 'cpu'
    model, stride, imgsz = load_model(weights, device, imgsz, trace)
    dataset = setup_dataloader(source, imgsz, stride, webcam)
    names, colors = get_names_colors(model)
    if device.type != 'cpu':
        model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))
    return {
        'source': source, 'weights': weights, 'view_img': view_img, 'save_txt': save_txt, 'imgsz': imgsz, 'trace': trace,
        'save_img_flag': save_img_flag, 'webcam': webcam, 'save_dir': save_dir, 'device': device, 'half': half,
        'model': model, 'stride': stride, 'dataset': dataset, 'names': names, 'colors': colors
    }

def preprocess_image(img, device, half):
    img = torch.from_numpy(img).to(device)
    img = img.half() if half else img.float()
    img /= 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)
    return img

def warmup_model(model, img, device, old_img_b, old_img_h, old_img_w):
    if device.type != 'cpu' and (old_img_b != img.shape[0] or old_img_h != img.shape[2] or old_img_w != img.shape[3]):
        old_img_b = img.shape[0]
        old_img_h = img.shape[2]
        old_img_w = img.shape[3]
        for _ in range(3):
            model(img, augment=opt.augment)[0]
    return old_img_b, old_img_h, old_img_w

def inference(model, img):
    t1 = time_synchronized()
    with torch.no_grad():
        pred = model(img, augment=opt.augment)[0]
    t2 = time_synchronized()
    return pred, t1, t2

def postprocess_predictions(pred, opt):
    pred = non_max_suppression(pred, opt.conf_thres, opt.iou_thres, classes=opt.classes, agnostic=opt.agnostic_nms)
    t3 = time_synchronized()
    return pred, t3

def handle_detection_result(i, det, path, im0s, img, opt, env):
    if env['webcam']:
        p, im0, frame = path[i], im0s[i].copy(), env['dataset'].count
        s = f'{i}: '
    else:
        p, im0, frame = path, im0s, getattr(env['dataset'], 'frame', 0)
        s = ''
    p = Path(p)
    save_path = str(env['save_dir'] / p.name)
    txt_path = str(env['save_dir'] / 'labels' / p.stem) + ('' if env['dataset'].mode == 'image' else f'_{frame}')
    gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]
    s += process_detections(det, img, im0, env['names'], env['colors'], env['save_txt'], env['save_img_flag'], env['view_img'], txt_path, gn, opt)
    return p, im0, s, save_path, txt_path, gn, frame

def show_and_save_results(view_img, p, im0, save_img_flag, dataset, save_path, vid_path, vid_writer, vid_cap):
    if view_img:
        cv2.imshow(str(p), im0)
        cv2.waitKey(1)
    if save_img_flag:
        vid_path, vid_writer = save_results(dataset, save_path, im0, vid_path, vid_writer, vid_cap)
    return vid_path, vid_writer

def detect():
    env = setup_detection_env(opt)
    old_img_w = old_img_h = env['imgsz']
    old_img_b = 1
    vid_path, vid_writer = None, None
    t0 = time.time()
    for path, img, im0s, vid_cap in env['dataset']:
        img = preprocess_image(img, env['device'], env['half'])
        old_img_b, old_img_h, old_img_w = warmup_model(env['model'], img, env['device'], old_img_b, old_img_h, old_img_w)
        pred, t1, t2 = inference(env['model'], img)
        pred, t3 = postprocess_predictions(pred, opt)
        for i, det in enumerate(pred):
            p, im0, s, save_path = handle_detection_result(
                i, det, path, im0s, img, opt, env
            )
            print(f'{s}Done. ({(1E3 * (t2 - t1)):.1f}ms) Inference, ({(1E3 * (t3 - t2)):.1f}ms) NMS')
            vid_path, vid_writer = show_and_save_results(env['view_img'], p, im0, env['save_img_flag'], env['dataset'], save_path, vid_path, vid_writer, vid_cap)
    print(f'Done. ({time.time() - t0:.3f}s)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default='yolov7.pt', help='model.pt path(s)')
    parser.add_argument('--source', type=str, default='inference/images', help='source')  # file/folder, 0 for webcam
    parser.add_argument('--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='object confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='IOU threshold for NMS')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--view-img', action='store_true', help='display results')
    parser.add_argument('--save-txt', action='store_true', help='save results to *.txt')
    parser.add_argument('--save-conf', action='store_true', help='save confidences in --save-txt labels')
    parser.add_argument('--nosave', action='store_true', help='do not save images/videos')
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class: --class 0, or --class 0 2 3')
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--update', action='store_true', help='update all models')
    parser.add_argument('--project', default='runs/detect', help='save results to project/name')
    parser.add_argument('--name', default='exp', help='save results to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    parser.add_argument('--no-trace', action='store_true', help='don`t trace model')
    opt = parser.parse_args()
    print(opt)
    #check_requirements(exclude=('pycocotools', 'thop'))

    with torch.no_grad():
        if opt.update:  # update all models (to fix SourceChangeWarning)
            for opt.weights in ['yolov7.pt']:
                detect()
                strip_optimizer(opt.weights)
        else:
            detect()
