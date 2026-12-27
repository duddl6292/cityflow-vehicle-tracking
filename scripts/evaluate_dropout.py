"""Compare recovery after a controlled detection gap for an annotated vehicle."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from evaluate_tracking import evaluate, load_gt, match_frame
from inspect_detections import HighConfidenceTracker, TwoStageTracker, calculate_iou, load_detections


TRACKERS = {"high_only": HighConfidenceTracker, "two_stage": TwoStageTracker}


def target_observations(gt_frames, detections, min_iou):
    """Assign each removable detection to its best-overlapping annotated vehicle."""
    targets = defaultdict(dict)
    gt_presence = defaultdict(set)
    for frame, boxes in gt_frames.items():
        for identity, _ in boxes:
            gt_presence[identity].add(frame)
        for index, detection in enumerate(detections.get(frame, [])):
            scored = sorted(
                (calculate_iou(box, detection["bbox"]), identity) for identity, box in boxes
            )
            if not scored:
                continue
            best, identity = scored[-1]
            if best >= min_iou and (len(scored) == 1 or best > scored[-2][0]):
                targets[identity].setdefault(frame, set()).add(index)
    return targets, gt_presence


def choose_cases(targets, presence, lengths, recovery_window, count, gt_id, start_frame):
    longest = max(lengths)
    cases = []
    ids = [gt_id] if gt_id is not None else sorted(targets)
    for identity in ids:
        detected = targets.get(identity, {})
        frames = [start_frame] if start_frame is not None else sorted(detected)
        for start in frames:
            annotation_span = range(start - 1, start + longest + recovery_window)
            detection_span = range(start - 1, start + longest + 1)
            if (all(frame in presence[identity] for frame in annotation_span)
                    and all(frame in detected for frame in detection_span)):
                cases.append((identity, start))
                break
        if len(cases) == count:
            break
    return cases


def track_frames(tracker_class, detections, through, removed=None, report_from=1):
    tracker = tracker_class(high_threshold=0.6, min_iou=0.3, max_missed=20)
    removed = removed or {}
    output = {}
    for frame in range(1, through+1):
        rows = detections.get(frame, [])
        if frame in removed:
            rows = [row for index, row in enumerate(rows) if index not in removed[frame]]
        visible = tracker.update(rows)
        if frame >= report_from and visible:
            output[frame] = [(track.track_id, track.bbox) for track in visible]
    return output


def measure_recovery(gt_frames, tracks, identity, start, resume, through, min_iou, fps):
    matches = {
        frame: match_frame(gt_frames[frame], tracks.get(frame, []), min_iou).get(identity)
        for frame in range(start-1, through+1)
    }
    before = matches[start-1]
    recovered = next((frame for frame in range(resume, through+1) if matches[frame] is not None), None)
    after = matches[recovered] if recovered is not None else None
    latency = recovered-resume if recovered is not None else None
    return {
        "pre_gap_id": before,
        "post_gap_id": after,
        "recovery_frame": recovered,
        "delay_frames": latency,
        "delay_seconds": round(latency/fps, 3) if latency is not None and fps else None,
        "same_id": before == after if before is not None and after is not None else None,
        "matched_during_gap": sum(matches[frame] is not None for frame in range(start,resume)),
    }


def run_experiment(detections, gt_frames, cases, targets, lengths, recovery_window, min_iou, fps):
    last = max(max(detections),max(gt_frames))
    baseline = {key: track_frames(tracker,detections,last) for key,tracker in TRACKERS.items()}
    baseline_metrics = {}
    for key, tracks in baseline.items():
        (matched, changes, reconnects), _ = evaluate(gt_frames,tracks,min_iou)
        baseline_metrics[key] = {"matched_gt_boxes":matched,"id_changes":changes,"reconnections":reconnects}
    comparisons = []
    for identity, start in cases:
        for length in lengths:
            resume = start+length
            through = resume+recovery_window-1
            removed = {frame: targets[identity][frame] for frame in range(start,resume)}
            comparison = {"gt_id":identity,"start_frame":start,"gap_frames":length,
                          "first_restored_detection_frame":resume,
                          "removed_detections":sum(map(len,removed.values())), "methods":{}}
            for key, tracker in TRACKERS.items():
                masked_tracks = track_frames(tracker,detections,through,removed,report_from=start-1)
                comparison["methods"][key] = {
                    "baseline":measure_recovery(gt_frames,baseline[key],identity,start,resume,through,min_iou,fps),
                    "dropout":measure_recovery(gt_frames,masked_tracks,identity,start,resume,through,min_iou,fps),
                }
            comparisons.append(comparison)
    return baseline_metrics,comparisons


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections-csv", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gt-id", type=int)
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--cases", type=int, default=5)
    parser.add_argument("--lengths", type=int, nargs="+", default=[3,5,10])
    parser.add_argument("--recovery-window", type=int, default=20)
    parser.add_argument("--min-iou", type=float, default=0.5)
    parser.add_argument("--fps", type=float, help="FPS from the original video or detection run metadata")
    args = parser.parse_args()
    if (args.gt_id is None) != (args.start_frame is None):
        parser.error("--gt-id and --start-frame must be specified together")
    if (not 1 <= args.cases <= 20 or not 1 <= args.recovery_window <= 300
            or any(not 1 <= length <= 300 for length in args.lengths)):
        parser.error("use 1–20 cases and gap/recovery lengths of 1–300 frames")
    if not 0 < args.min_iou <= 1 or args.fps is not None and not 0 < args.fps < float("inf"):
        parser.error("IoU must be in (0, 1] and FPS must be finite and positive")

    try:
        detections = load_detections(args.detections_csv)
        gt_frames = load_gt(args.gt)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if not detections or not gt_frames:
        parser.error("detections and GT must contain at least one frame")
    lengths = sorted(set(args.lengths))
    targets,presence = target_observations(gt_frames,detections,args.min_iou)
    cases = choose_cases(targets,presence,lengths,args.recovery_window,args.cases,args.gt_id,args.start_frame)
    if not cases:
        parser.error("no window has continuous GT and source detections around the requested gaps")
    baseline,comparisons = run_experiment(detections,gt_frames,cases,targets,lengths,
                                          args.recovery_window,args.min_iou,args.fps)
    report = {
        "inputs":{"detections_sha256":sha256(args.detections_csv),"gt_sha256":sha256(args.gt)},
        "fps":args.fps,"evaluation_iou":args.min_iou,"recovery_window":args.recovery_window,
        "case_selection":"requested GT ID and start frame" if args.gt_id is not None else
                         "ascending GT ID, first eligible window for each ID",
        "gt_box_count":sum(map(len,gt_frames.values())),"baseline":baseline,"comparisons":comparisons,
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"{len(cases)} GT vehicles, {len(comparisons)} dropout comparisons: {args.output}")


if __name__ == "__main__":
    main()
