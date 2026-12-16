"""박스 인스턴스 분할 모델 학습. perception_data.py가 만든 상부·보조 카메라 영상으로 Mask R-CNN(torchvision, COCO 사전 학습)을 미세 조정한다.
Isaac Sim 없이 torch와 OpenCV만 쓴다.

실행: python sim_isaac/seg_train.py --epochs 12
결과: sim_isaac/out/seg/model.pt, sim_isaac/out/seg/train.json (검증 결과)

- 클래스는 "박스" 하나다. 어느 상품인지는 분할한 영역을 외관 갤러리(cell_logic.Gallery)로 따로 가린다.
  상품이 늘 때마다 분할 모델을 다시 학습하지 않으려는 것이다
- 모델: maskrcnn_resnet50_fpn_v2, COCO 가중치 (BSD 라이선스). YOLO 분할(Ultralytics)은 AGPL이라 이 레포(MIT)에 넣지 않았다
- 두 카메라 영상을 섞어 모델 하나로 학습한다. 깊이는 입력에 넣지 않는다 (사전 학습 가중치가 색 영상용이다).
  깊이는 분할 뒤 높이, 층, 자세를 구하는 데 쓴다 (perception.py)
- 검증은 정렬한 장면의 마지막 10%(마지막 seed 폴더의 뒤쪽 장면)다. 같은 무작위 규칙으로 만든 장면이지만 학습 장면과 겹치지 않는다.
  IoU 0.5 이상으로 맞춘 박스의 재현율, 정밀도, 마스크 IoU를 잰다
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

HERE = Path(__file__).resolve().parent
DATA = HERE / "out" / "perception"
OUT = HERE / "out" / "seg"
MIN_AREA = 40  # 이보다 작게 보이는 박스 조각(거의 가려진 것)은 정답에서 뺀다 (px)


def samples(root: Path = DATA) -> list[tuple[Path, str]]:
    """(장면 파일 앞부분, 카메라) 목록."""
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*_top.png")):
            stem = f.with_name(f.name.removesuffix("_top.png"))
            out += [(stem, "top"), (stem, "assist")]
    return out


def load(stem: Path, cam: str) -> tuple[np.ndarray, np.ndarray]:
    rgb = cv2.imread(f"{stem}_{cam}.png")[..., ::-1].copy()
    mask = cv2.imread(f"{stem}_{cam}_mask.png", cv2.IMREAD_UNCHANGED)
    return rgb, mask


def target(mask: np.ndarray) -> dict:
    ids = [i for i in np.unique(mask) if i and (mask == i).sum() >= MIN_AREA]
    masks = np.stack([mask == i for i in ids]) if ids else np.zeros((0, *mask.shape), bool)
    boxes = []
    for m in masks:
        ys, xs = np.nonzero(m)
        boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return {"boxes": torch.tensor(np.array(boxes, np.float32).reshape(-1, 4)), "labels": torch.ones(len(ids), dtype=torch.int64),
            "masks": torch.from_numpy(masks.astype(np.uint8))}


def augment(rgb: np.ndarray, mask: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """색, 밝기, 흐림, 잡음, 좌우 뒤집기. 실물 카메라와 조명 차이를 흉내 낸다."""
    img = rgb.astype(np.float32)
    img = img * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20)
    img = img * np.array([rng.uniform(0.9, 1.1) for _ in range(3)], np.float32)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
    img = img + np.random.normal(0, rng.uniform(0, 6), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()
    return img, mask


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255


def make_model(pretrained: bool = True):
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None,
                                     box_detections_per_img=40)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(model.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    return model


def load_model(path: Path = OUT / "model.pt", device: str = "cuda"):
    model = make_model(pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def predict(model, rgb: np.ndarray, score: float = 0.6, device: str = "cuda") -> list[dict]:
    """박스 인스턴스 목록: score, 마스크(bool), 바운딩 박스."""
    out = model([to_tensor(rgb).to(device)])[0]
    found = []
    for s, m, b in zip(out["scores"].cpu().numpy(), out["masks"].cpu().numpy(), out["boxes"].cpu().numpy()):
        if s >= score:
            found.append({"score": float(s), "mask": m[0] > 0.5, "bbox": b.tolist()})
    return found


def match(pred: list[np.ndarray], gt: list[np.ndarray], thr: float = 0.5) -> list[tuple[int, int, float]]:
    """IoU가 큰 쌍부터 하나씩 짝짓는다."""
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            inter = np.logical_and(p, g).sum()
            if inter:
                pairs.append((inter / np.logical_or(p, g).sum(), i, j))
    used_p, used_g, out = set(), set(), []
    for iou, i, j in sorted(pairs, reverse=True):
        if iou >= thr and i not in used_p and j not in used_g:
            used_p.add(i), used_g.add(j)
            out.append((i, j, float(iou)))
    return out


def evaluate(model, items: list[tuple[Path, str]], device: str) -> dict:
    model.eval()
    res = {}
    for cam in ("top", "assist"):
        tp = n_pred = n_gt = 0
        ious = []
        for stem, c in items:
            if c != cam:
                continue
            rgb, mask = load(stem, cam)
            gt = [mask == i for i in np.unique(mask) if i and (mask == i).sum() >= MIN_AREA]
            pred = [p["mask"] for p in predict(model, rgb, device=device)]
            m = match(pred, gt)
            tp += len(m)
            n_pred += len(pred)
            n_gt += len(gt)
            ious += [iou for *_, iou in m]
        res[cam] = {"recall": tp / max(n_gt, 1), "precision": tp / max(n_pred, 1), "mask_iou": float(np.mean(ious)) if ious else 0.0,
                    "boxes": n_gt}
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--limit", type=int, default=0, help="장면 수를 줄여 빨리 시험할 때")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = samples()
    stems = sorted({s for s, _ in items})
    if args.limit:
        stems = stems[: args.limit]
    n_val = max(1, len(stems) // 10)
    val_stems, train_stems = set(stems[-n_val:]), set(stems[:-n_val])
    train = [it for it in items if it[0] in train_stems]
    val = [it for it in items if it[0] in val_stems]
    print(f"[학습] 장면 {len(train_stems)}개(영상 {len(train)}장), 검증 장면 {len(val_stems)}개(영상 {len(val)}장), {device}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    model = make_model().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    steps = args.epochs * (len(train) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    rng = random.Random(0)
    t0, history = time.time(), []
    for epoch in range(args.epochs):
        model.train()
        rng.shuffle(train)
        losses = []
        for k in range(0, len(train) - args.batch + 1, args.batch):
            images, targets = [], []
            for stem, cam in train[k:k + args.batch]:
                rgb, mask = augment(*load(stem, cam), rng)
                images.append(to_tensor(rgb).to(device))
                targets.append({key: v.to(device) for key, v in target(mask).items()})
            with torch.autocast(device, enabled=device == "cuda"):
                loss = sum(model(images, targets).values())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.detach()))
        res = evaluate(model, val, device)
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), **res})
        print(f"[학습] {epoch + 1}/{args.epochs} 손실 {np.mean(losses):.3f}, 검증 상부 재현율 {res['top']['recall']:.3f} 정밀도 {res['top']['precision']:.3f} "
              f"IoU {res['top']['mask_iou']:.3f}, 보조 재현율 {res['assist']['recall']:.3f} 정밀도 {res['assist']['precision']:.3f} "
              f"IoU {res['assist']['mask_iou']:.3f} ({(time.time() - t0) / 60:.1f}분)", flush=True)
        torch.save(model.state_dict(), OUT / "model.pt")
        (OUT / "train.json").write_text(json.dumps({"train_scenes": len(train_stems), "val_scenes": len(val_stems), "history": history},
                                                   ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
