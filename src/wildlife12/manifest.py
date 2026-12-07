import csv
import warnings


CLASSES = [
    "zebra", "wildebeest", "giraffe", "rhinoceros", "lion", "elephant",
    "jaguar", "baboon", "reindeer", "wolf", "bear", "sea_turtle",
]


def read_manifest(path):
    """Kiểm tra metadata toàn bộ split; chưa mở ảnh test."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        required = {"class_id", "label", "split", "sha256"}
        missing = required - fields
        if missing:
            raise ValueError(f"CSV thiếu cột: {sorted(missing)}")
        if not fields.intersection({"path", "relative_path"}):
            raise ValueError("CSV thiếu cột path (hoặc relative_path)")
        if not fields.intersection({"task_id", "introduced_task"}):
            raise ValueError("CSV thiếu cột task_id (hoặc introduced_task)")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest rỗng")
    ids, paths, groups, hashes = set(), set(), {}, {}
    missing_groups = 0
    for row in rows:
        # CSV trên Drive dùng path/task_id; giữ tên nội bộ cho Dataset.
        row["relative_path"] = row.get("path") or row.get("relative_path", "")
        row["introduced_task"] = row.get("task_id") or row.get("introduced_task", "")
        row["sample_id"] = row.get("sample_id") or row["relative_path"]
        if not row["relative_path"]:
            raise ValueError("Đường dẫn ảnh rỗng")
        cid = int(row["class_id"])
        if not 0 <= cid < len(CLASSES) or row["label"] != CLASSES[cid]:
            raise ValueError(f"Sai ID/nhãn: {row}")
        if int(row["introduced_task"]) != cid // 3:
            raise ValueError("introduced_task không đúng lịch lớp")
        if row["split"] not in {"train", "validation", "test"}:
            raise ValueError("split phải là train, validation hoặc test")
        if not row["sample_id"] or row["sample_id"] in ids:
            raise ValueError("sample_id rỗng hoặc trùng")
        ids.add(row["sample_id"])
        if row["relative_path"] in paths:
            raise ValueError("relative_path trùng")
        paths.add(row["relative_path"])
        digest = row["sha256"].lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("sha256 phải là mã băm 64 ký tự hex")
        row["sha256"] = digest
        if not row.get("group_id"):
            # Khi thiếu nhóm quan sát, chỉ có thể kiểm tra ảnh trùng byte.
            row["group_id"] = digest
            missing_groups += 1
        for key, index in [(row["group_id"], groups), (digest, hashes)]:
            if key in index and index[key] != row["split"]:
                raise ValueError(f"Rò rỉ nhóm/hash xuyên split: {key}")
            index[key] = row["split"]
        row["class_id"] = cid
    if missing_groups:
        warnings.warn(
            f"{missing_groups}/{len(rows)} ảnh thiếu group_id: dùng SHA-256 để kiểm tra "
            "ảnh trùng byte. Chưa kiểm chứng rò rỉ ảnh gần trùng/chuỗi quan sát; "
            "cần đối chiếu duplicate_candidates.csv và nhóm nguồn.",
            stacklevel=2,
        )
    return rows
