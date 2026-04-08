import os
import json
import glob
import sys

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

try:
    import imageio
    _HAS_IMAGEIO = True
except Exception:
    _HAS_IMAGEIO = False


def get_frame_count_cv2(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        return None
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return frames if frames > 0 else None


def get_frame_count_imageio(path):
    try:
        reader = imageio.get_reader(path)
        length = reader.count_frames()
        reader.close()
        return int(length)
    except Exception:
        try:
            # fallback to len(reader) for some formats
            reader = imageio.get_reader(path)
            length = len(list(reader))
            reader.close()
            return int(length)
        except Exception:
            return None


def get_frame_count(path):
    if _HAS_CV2:
        val = get_frame_count_cv2(path)
        if val is not None:
            return val
    if _HAS_IMAGEIO:
        val = get_frame_count_imageio(path)
        if val is not None:
            return val
    return None


def find_video_files(folder):
    patterns = ["**/*.mp4", "**/*.avi", "**/*.mov", "**/*.mkv", "**/*.MP4", "**/*.AVI"]
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(folder, p), recursive=True))
    return sorted(files)


def main():
    dataset_root = "D:\_work\Programming\Datasets\eyemovement\PG-Videos"
    
    dataset_root_attr = getattr(dataset_root, 'DATASET_ROOT', None)
    if not dataset_root_attr:
        print("DATASET_ROOT not found;")
        sys.exit(1)

    root = os.path.expanduser(dataset_root_attr)
    if not os.path.isdir(root):
        print(f"Dataset root not found: {root}")
        sys.exit(1)

    patients = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if not patients:
        print(f"No patient directories found under {root}")
        sys.exit(1)

    # Skip patient folders that don't contain label.json
    patients = [p for p in patients if os.path.isfile(os.path.join(root, p, 'label.json'))]
    if not patients:
        print(f"No patient directories with label.json found under {root}")
        sys.exit(1)

    # collect all test folder names seen across patients
    test_names = set()
    for p in patients:
        ppath = os.path.join(root, p)
        for entry in os.listdir(ppath):
            epath = os.path.join(ppath, entry)
            if os.path.isdir(epath):
                test_names.add(entry)

    if not test_names:
        print("No test subfolders found under patient folders.")
        sys.exit(1)

    result = {}
    selected = {}
    for test in sorted(test_names):
        min_frames = None
        min_patient = None
        for p in patients:
            # prepare selected mapping for this patient
            if p not in selected:
                selected[p] = {}

            test_path = os.path.join(root, p, test)
            if not os.path.isdir(test_path):
                continue

            # gather subdirectories under this test folder
            entries = [e for e in os.listdir(test_path)]
            subdirs = [d for d in entries if os.path.isdir(os.path.join(test_path, d))]

            # If there are subdirs, for each subdir compute its min video frames
            # then choose the subdir whose min-frame is the largest.
            chosen_subdir = ""
            if subdirs:
                best_min = None
                best_sub = None
                for sd in subdirs:
                    sd_path = os.path.join(test_path, sd)
                    vids = find_video_files(sd_path)
                    frames_list = []
                    for v in vids:
                        f = get_frame_count(v)
                        if f is not None:
                            frames_list.append(f)
                    if not frames_list:
                        continue
                    sd_min = min(frames_list)
                    if best_min is None or sd_min > best_min or (sd_min == best_min and sd > best_sub):
                        best_min = sd_min
                        best_sub = sd
                if best_sub is not None:
                    chosen_subdir = best_sub
                    videos = find_video_files(os.path.join(test_path, chosen_subdir))
                else:
                    # no videos in any subdir
                    videos = []
            else:
                # no subdirs, use test_path itself
                chosen_subdir = ""
                videos = find_video_files(test_path)

            # save the selected folder name for this patient/test
            selected[p][test] = chosen_subdir

            for v in videos:
                frames = get_frame_count(v)
                if frames is None:
                    frames = get_frame_count(v)
                if frames is None:
                    print(f"Warning: couldn't determine frames for {v}")
                    continue
                if min_frames is None or frames < min_frames:
                    min_frames = frames
                    min_patient = p

        # if no videos found at all, set to 0 and empty patient
        result[test] = {
            "min_frames": (min_frames if min_frames is not None else 0),
            "patient": (min_patient if min_patient is not None else "")
        }

    out_path = os.path.join(os.getcwd(), 'min_frames_for_test.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    sel_path = os.path.join(os.getcwd(), 'selected_folder.json')
    with open(sel_path, 'w', encoding='utf-8') as f:
        json.dump(selected, f, ensure_ascii=False, indent=4)

    print(f"Wrote {out_path} and {sel_path}")


if __name__ == '__main__':
    main()
