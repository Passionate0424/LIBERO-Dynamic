"""将同步任务区域叠加在同次采集的图像上。"""
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np

folder = Path(sys.argv[1])
with h5py.File(folder / "final_600.hdf5") as h5, np.load(folder / "sync_roi.npz", allow_pickle=False) as roi:
    group, = h5["data"].values()
    frames = []
    for t in (0, len(group["actions"]) // 2, len(group["actions"]) - 1):
        rgb = group["obs/agentview_rgb"][t].copy()
        mask = cv2.resize(roi["masks"][t].max(axis=0), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
        rgb[mask] = (rgb[mask] * 0.5 + np.array([255, 30, 30]) * 0.5).astype(np.uint8)
        frames.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert cv2.imwrite(str(folder / "sync_overlay.jpg"), np.concatenate(frames, axis=1))
