import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from Utils.control import LateralController
from Utils.fcw import ForwardCollisionWarning
from Utils.lane_det import PolynomialLaneDetector
from Utils.object_det import ObjectDetector
from Utils.object_tracker import ObjectTracker
from Utils.preprocess import extract_lane_binary
from Utils.roi import PerspectiveTransformer
from Utils.smoothing import KalmanLaneTracker


def natural_sort_key(path: Path):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def select_stratified_videos(dataset_dir: Path, fraction: float):
    selected = {}
    for cond_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        videos = sorted(cond_dir.glob("*.mp4"), key=natural_sort_key)
        if not videos:
            continue
        k = max(1, int(round(len(videos) * fraction)))
        # Deterministic evenly-spaced sampling across the condition
        indices = np.linspace(0, len(videos) - 1, k, dtype=int)
        # Ensure unique indices if rounding collides
        chosen = [videos[i] for i in sorted(set(indices.tolist()))]
        selected[cond_dir.name] = (chosen, len(videos))
    return selected


def evaluate_video(video_path: Path, cfg: dict, transformer, detector, controller, obj_detector, fcw):
    width = int(cfg["video"]["width"])
    height = int(cfg["video"]["height"])
    obj_cfg = cfg.get("objects", {})
    detect_every_n = max(1, int(obj_cfg.get("detect_every_n_frames", 1)))

    tracker = KalmanLaneTracker(cfg["tracker"])
    obj_tracker = ObjectTracker(
        iou_threshold=obj_cfg.get("tracker_iou_threshold", 0.25),
        max_age=obj_cfg.get("tracker_max_age", 10),
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": f"Cannot open {video_path}"}

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_dt = 1.0 / source_fps

    states = Counter()
    fcw_states = Counter()
    methods = Counter()
    latencies_ms = []
    confidences = []
    offsets_m = []
    curvatures_m = []
    steers_deg = []
    obj_counts = []
    lead_dists = []
    lead_ttcs = []

    prev_left = None
    prev_right = None
    last_raw_dets = []
    frame_idx = 0

    try:
        while True:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (width, height))
            binary = extract_lane_binary(frame, cfg["preprocessing"])
            bev_binary = transformer.warp(binary)
            det = detector.detect(bev_binary, prev_left=prev_left, prev_right=prev_right)
            tracked = tracker.update(det)
            prev_left = tracked["left_fit"]
            prev_right = tracked["right_fit"]

            ctrl = controller.compute(width, height, prev_left, prev_right, tracked["confidence"])

            if obj_detector is not None:
                if frame_idx % detect_every_n == 0:
                    last_raw_dets = obj_detector.detect(frame)
                tracked_objs = obj_tracker.update(last_raw_dets)
                fcw_out = fcw.evaluate(
                    tracked_objs, transformer, prev_left, prev_right, width, height, frame_dt
                )
            else:
                fcw_out = None

            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            states[ctrl["state"]] += 1
            methods[det["method"]] += 1
            confidences.append(tracked["confidence"])
            steers_deg.append(abs(ctrl["steering_deg"]))
            if ctrl["offset_m"] is not None:
                offsets_m.append(abs(ctrl["offset_m"]))
            if ctrl["curvature_m"] is not None:
                curvatures_m.append(ctrl["curvature_m"])

            if fcw_out is not None:
                fcw_states[fcw_out["state"]] += 1
                obj_counts.append(len(fcw_out["objects"]))
                if fcw_out["lead_distance_m"] is not None:
                    lead_dists.append(fcw_out["lead_distance_m"])
                if fcw_out["lead_ttc_s"] is not None:
                    lead_ttcs.append(fcw_out["lead_ttc_s"])

            frame_idx += 1
    finally:
        cap.release()

    if frame_idx == 0:
        return {"error": f"0 frames read in {video_path}"}

    tracked_frames = frame_idx - states["STANDBY"]
    mean_lat = float(np.mean(latencies_ms))
    p95_lat = float(np.percentile(latencies_ms, 95))

    return {
        "video": video_path.name,
        "frames": frame_idx,
        "tracked_pct": 100.0 * tracked_frames / frame_idx,
        "lka_frames": states["LKA ACTIVE"],
        "ldw_frames": states["LDW LEFT"] + states["LDW RIGHT"],
        "standby_frames": states["STANDBY"],
        "poly_search_pct": 100.0 * methods["poly_search"] / frame_idx,
        "mean_conf": float(np.mean(confidences)),
        "mean_abs_offset_m": float(np.mean(offsets_m)) if offsets_m else None,
        "median_curv_m": float(np.median(curvatures_m)) if curvatures_m else None,
        "mean_abs_steer_deg": float(np.mean(steers_deg)),
        "avg_objects": float(np.mean(obj_counts)) if obj_counts else 0.0,
        "frames_with_objects": int(sum(1 for c in obj_counts if c > 0)),
        "fcw_clear": fcw_states["CLEAR"],
        "fcw_caution": fcw_states["CAUTION"],
        "fcw_warning": fcw_states["FCW WARNING"],
        "min_lead_dist_m": float(np.min(lead_dists)) if lead_dists else None,
        "min_ttc_s": float(np.min(lead_ttcs)) if lead_ttcs else None,
        "mean_latency_ms": mean_lat,
        "p95_latency_ms": p95_lat,
        "avg_fps": 1000.0 / mean_lat if mean_lat > 0 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark ADAS pipeline across multi-condition dataset.")
    parser.add_argument("--dataset", type=str, required=True, help="Root dataset folder with condition subfolders")
    parser.add_argument("--fraction", type=float, default=0.5, help="Fraction of clips per condition (default 0.5)")
    parser.add_argument("--config", type=str, default=str(BASE_DIR / "config.json"))
    parser.add_argument("--out-csv", type=str, default=str(BASE_DIR / "Output" / "dataset_benchmark_50pct.csv"))
    parser.add_argument("--out-json", type=str, default=str(BASE_DIR / "Output" / "dataset_benchmark_50pct.json"))
    parser.add_argument("--disable-objects", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    width = int(cfg["video"]["width"])
    height = int(cfg["video"]["height"])
    transformer = PerspectiveTransformer(
        width,
        height,
        cfg["perspective"]["src_points_norm"],
        cfg["perspective"]["dst_points_norm"],
    )
    detector = PolynomialLaneDetector(cfg["detection"])
    controller = LateralController(cfg["metrics"], cfg["control"])

    obj_detector = None
    fcw = None
    if not args.disable_objects and cfg.get("objects", {}).get("enabled", True):
        obj_detector = ObjectDetector(cfg["objects"], base_dir=BASE_DIR)
        fcw = ForwardCollisionWarning(cfg["fcw"])
        # Warm up PyTorch model once so clip #1 latency isn't skewed
        obj_detector.detect(np.zeros((height, width, 3), dtype=np.uint8))

    dataset_dir = Path(args.dataset)
    selected = select_stratified_videos(dataset_dir, args.fraction)

    all_rows = []
    cond_summaries = {}
    t_start = time.perf_counter()

    for cond, (videos, total_in_cond) in selected.items():
        print(f"\n=== Condition: {cond} ({len(videos)}/{total_in_cond} clips) ===", flush=True)
        cond_rows = []
        for idx, vpath in enumerate(videos, 1):
            res = evaluate_video(vpath, cfg, transformer, detector, controller, obj_detector, fcw)
            res["condition"] = cond
            all_rows.append(res)
            cond_rows.append(res)
            if "error" in res:
                print(f"  [{idx:02d}/{len(videos):02d}] {vpath.name}: ERROR {res['error']}", flush=True)
            else:
                print(
                    f"  [{idx:02d}/{len(videos):02d}] {vpath.name:<10} | "
                    f"frames={res['frames']:4d} | tracked={res['tracked_pct']:5.1f}% "
                    f"(LKA={res['lka_frames']}, LDW={res['ldw_frames']}, STBY={res['standby_frames']}) | "
                    f"conf={res['mean_conf']:.2f} | objs/f={res['avg_objects']:.2f} "
                    f"(caut={res['fcw_caution']}, warn={res['fcw_warning']}) | "
                    f"{res['avg_fps']:4.1f} FPS",
                    flush=True,
                )

        valid = [r for r in cond_rows if "error" not in r]
        if valid:
            tot_frames = sum(r["frames"] for r in valid)
            tot_lka = sum(r["lka_frames"] for r in valid)
            tot_ldw = sum(r["ldw_frames"] for r in valid)
            tot_stby = sum(r["standby_frames"] for r in valid)
            tot_caut = sum(r["fcw_caution"] for r in valid)
            tot_warn = sum(r["fcw_warning"] for r in valid)
            tot_obj_frames = sum(r["frames_with_objects"] for r in valid)
            weighted_lat = sum(r["mean_latency_ms"] * r["frames"] for r in valid) / tot_frames
            weighted_conf = sum(r["mean_conf"] * r["frames"] for r in valid) / tot_frames
            weighted_objs = sum(r["avg_objects"] * r["frames"] for r in valid) / tot_frames
            weighted_poly = sum(r["poly_search_pct"] * r["frames"] for r in valid) / tot_frames
            offs = [r["mean_abs_offset_m"] for r in valid if r["mean_abs_offset_m"] is not None]
            leads = [r["min_lead_dist_m"] for r in valid if r["min_lead_dist_m"] is not None]
            ttcs = [r["min_ttc_s"] for r in valid if r["min_ttc_s"] is not None]

            cond_summaries[cond] = {
                "clips_tested": len(valid),
                "clips_total": total_in_cond,
                "total_frames": tot_frames,
                "tracked_pct": 100.0 * (tot_frames - tot_stby) / tot_frames,
                "lka_pct": 100.0 * tot_lka / tot_frames,
                "ldw_pct": 100.0 * tot_ldw / tot_frames,
                "standby_pct": 100.0 * tot_stby / tot_frames,
                "poly_search_pct": weighted_poly,
                "mean_conf": weighted_conf,
                "mean_abs_offset_m": float(np.mean(offs)) if offs else None,
                "avg_objects_per_frame": weighted_objs,
                "frames_with_objects_pct": 100.0 * tot_obj_frames / tot_frames,
                "fcw_caution_frames": tot_caut,
                "fcw_warning_frames": tot_warn,
                "min_lead_dist_m": float(np.min(leads)) if leads else None,
                "min_ttc_s": float(np.min(ttcs)) if ttcs else None,
                "mean_latency_ms": weighted_lat,
                "avg_fps": 1000.0 / weighted_lat if weighted_lat > 0 else 0.0,
            }

    valid_all = [r for r in all_rows if "error" not in r]
    tot_frames = sum(r["frames"] for r in valid_all)
    tot_stby = sum(r["standby_frames"] for r in valid_all)
    tot_lka = sum(r["lka_frames"] for r in valid_all)
    tot_ldw = sum(r["ldw_frames"] for r in valid_all)
    weighted_lat = sum(r["mean_latency_ms"] * r["frames"] for r in valid_all) / max(tot_frames, 1)
    overall = {
        "clips_tested": len(valid_all),
        "total_frames": tot_frames,
        "tracked_pct": 100.0 * (tot_frames - tot_stby) / max(tot_frames, 1),
        "lka_pct": 100.0 * tot_lka / max(tot_frames, 1),
        "ldw_pct": 100.0 * tot_ldw / max(tot_frames, 1),
        "standby_pct": 100.0 * tot_stby / max(tot_frames, 1),
        "mean_latency_ms": weighted_lat,
        "avg_fps": 1000.0 / weighted_lat if weighted_lat > 0 else 0.0,
        "wall_time_s": time.perf_counter() - t_start,
    }

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "condition", "video", "frames", "tracked_pct", "lka_frames", "ldw_frames",
        "standby_frames", "poly_search_pct", "mean_conf", "mean_abs_offset_m",
        "median_curv_m", "mean_abs_steer_deg", "avg_objects", "frames_with_objects",
        "fcw_clear", "fcw_caution", "fcw_warning", "min_lead_dist_m", "min_ttc_s",
        "mean_latency_ms", "p95_latency_ms", "avg_fps",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in valid_all:
            w.writerow(r)

    out_json = Path(args.out_json)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"overall": overall, "by_condition": cond_summaries}, f, indent=2)

    print("\n=== OVERALL 50% DATASET BENCHMARK SUMMARY ===")
    print(json.dumps({"overall": overall, "by_condition": cond_summaries}, indent=2))
    print(f"Saved CSV  : {out_csv}")
    print(f"Saved JSON : {out_json}")


if __name__ == "__main__":
    main()
