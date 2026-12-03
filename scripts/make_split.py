from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from efcil.data.task_split import create_disjoint_split  # noqa: E402

CIFAR100_FINE_NAMES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar", " cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm",
]

SAMPLE_CUB_GENERA = [
    "Black_footed_Albatross", "Laysan_Albatross", "Sooty_Albatross", "Groove_billed_Ani", "Crested_Auklet",
    "Least_Auklet", "Parakeet_Auklet", "Rhinoceros_Auklet", "Brewer_Blackbird", "Red_winged_Blackbird",
    "Rusty_Blackbird", "Yellow_headed_Blackbird", "Bobolink", "Indigo_Bunting", "Lazuli_Bunting",
    "Painted_Bunting", "Cardinal", "Spotted_Catbird", "Gray_Catbird", "Yellow_breasted_Chat",
    "Eastern_Towhee", "Chuck_will_Widow", "Brandt_Cormorant", "Red_faced_Cormorant", "Pelagic_Cormorant",
    "Bronzed_Cowbird", "Shiny_Cowbird", "Brown_Creeper", "American_Crow", "Fish_Crow",
    "Black_billed_Cuckoo", "Mangrove_Cuckoo", "Yellow_billed_Cuckoo", "Gray_crowned_Rosy_Finch", "Purple_Finch",
    "Northern_Flicker", "Acadian_Flycatcher", "Great_Crested_Flycatcher", "Least_Flycatcher", "Olive_sided_Flycatcher",
]


def load_cub_names_if_present(cub_root: Path | None) -> dict[str, str]:
    if cub_root and (cub_root / "CUB_200_2011" / "classes.txt").exists():
        names: dict[str, str] = {}
        with open(cub_root / "CUB_200_2011" / "classes.txt", "r", encoding="utf-8") as f:
            for line in f:
                cid_s, raw_name = line.strip().split()
                clean = raw_name.split(".", 1)[-1]
                names[str(int(cid_s) - 1)] = clean
        return names
    # Fallback tên loài chim CUB-200 chuẩn cho đến khi giải nén CUB_200_2011.tgz thật
    out: dict[str, str] = {}
    for i in range(200):
        if i < len(SAMPLE_CUB_GENERA):
            out[str(i)] = SAMPLE_CUB_GENERA[i]
        else:
            out[str(i)] = f"CUB_Species_{i + 1:03d}"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo Task Split class-disjoint cố định cho EFCIL")
    parser.add_argument("--dataset", choices=["cifar100", "cub200"], required=True)
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1993)
    parser.add_argument("--data-root", type=str, default="")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    if args.dataset == "cifar100":
        num_classes = 100
        names = {str(i): CIFAR100_FINE_NAMES[i].strip() for i in range(100)}
    else:
        num_classes = 200
        names = load_cub_names_if_present(Path(args.data_root) if args.data_root else None)

    split = create_disjoint_split(
        dataset=args.dataset,
        num_classes=num_classes,
        num_tasks=args.tasks,
        seed=args.seed,
        class_names=names,
    )
    split.save(args.out)
    print(f"Đã lưu Task Split ({args.dataset}, T={args.tasks}, seed={args.seed}) tại: {args.out}")


if __name__ == "__main__":
    main()

