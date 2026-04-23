"""MESS dataset registry — single source of truth for all MESS-protocol datasets.

Each MESSDatasetSpec describes one dataset. `register_mess.py` loops over REGISTRY
and registers train / eval / N-shot subsets, and generates class JSON files
under `datasets/mess/<name>.json`.

Class lists are copied from the MESS repo's `CLASSES` (NOT CLASSES_OFFICIAL).
Source: /home/user/mnt1/OVSS/MESS/mess/datasets/register_<name>.py
"""
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Tuple, Union
import os

from ._cub200_classes import CUB_200_CLASSES

# Data roots — override via env vars if needed.
MESS_ROOT = os.environ.get("MESS_DATASETS_ROOT", "/home/stk14570/OVSS/jhk/OVSS/MESS_dataset")
UDD_ROOT  = os.environ.get("UDD_DATASETS_ROOT",  "/home/stk14570/OVSS/jhk/OVSS/CAT-Seg/datasets")

# D-DPO canonical 120-element permutation for UDD5 (seed=42). Preserved
# verbatim so N-shot subsets stay bit-identical with historical runs.
UDD5_SEED42_PERM: Tuple[int, ...] = (
    44, 47, 4, 55, 26, 64, 73, 10, 40, 107, 18, 62, 11, 36, 89, 91, 109,
    0, 88, 104, 65, 45, 31, 70, 42, 12, 15, 114, 76, 97, 24, 78, 22, 96,
    56, 110, 30, 53, 118, 9, 33, 25, 69, 28, 98, 85, 5, 90, 68, 39,
    49, 35, 16, 66, 34, 113, 7, 43, 72, 67, 83, 27, 19, 95, 100, 8, 13,
    84, 3, 17, 38, 117, 6, 77, 111, 94, 54, 50, 80, 46, 81, 61, 116,
    79, 93, 41, 58, 48, 101, 57, 75, 32, 112, 59, 63, 105, 37, 29, 115,
    1, 52, 21, 2, 23, 103, 99, 87, 108, 74, 86, 82, 119, 20, 60, 71,
    106, 14, 92, 51, 102,
)
assert len(UDD5_SEED42_PERM) == 120

# Standard shot sizes to register. Filtered by N <= train_count at registration.
DEFAULT_SHOT_SIZES: Tuple[int, ...] = (
    1, 2, 3, 4, 5, 8, 10, 16, 17, 20, 32, 50, 64, 100, 120, 200, 500, 1000,
)


@dataclass(frozen=True)
class MESSDatasetSpec:
    """One MESS dataset (or sub-variant like paxray_lungs)."""
    name: str                          # canonical short name: "atlantis", "udd5", "paxray_lungs"
    root: str                          # absolute path to dataset root
    classes: Tuple[str, ...]           # class list in index order (from MESS CLASSES)
    train_images: str                  # subdir under root (e.g., "images_detectron2/train")
    train_annotations: str
    eval_images: str
    eval_annotations: str
    eval_split: Literal["val", "test"] # register name suffix: <name>_mess_<eval_split>_sem_seg
    image_ext: str = "jpg"
    gt_ext: str = "png"
    background_class: int = 255        # 255 = no explicit bg; else class idx
    # CoI: "all" -> list(range(num_classes)); tuple -> explicit indices
    coi: Union[Literal["all"], Tuple[int, ...]] = "all"
    is_mess_paper: bool = True         # False for UDD5 (our custom MESS-style adaptation)
    # Optional: deterministic N-shot permutation (UDD5 uses D-DPO seed=42)
    shot_permutation: Optional[Tuple[int, ...]] = None
    # Optional shot sizes override (default: DEFAULT_SHOT_SIZES)
    shot_sizes: Optional[Tuple[int, ...]] = None
    # Optional: deterministic eval subset for fast experimentation.
    # When set, registers an extra `<name>_mess_<split>_subset{N}_sem_seg`
    # alongside the full eval split. The full split is NEVER overridden.
    # Indices = RandomState(eval_subset_seed).choice(n_eval, N, replace=False).
    eval_subset_n: Optional[int] = None
    eval_subset_seed: int = 0
    # Optional per-dataset default for v5's --eval-interval flag. When the user
    # omits --eval-interval, v5 uses this (else falls back to its own default).
    # Small-train datasets (cwfid=39, chase_db1=8) benefit from lower values.
    default_eval_interval: Optional[int] = None
    notes: str = ""

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def coi_indices(self) -> List[int]:
        if self.coi == "all":
            return list(range(self.num_classes))
        return list(self.coi)

    @property
    def train_register_name(self) -> str:
        return f"{self.name}_mess_train_sem_seg"

    @property
    def eval_register_name(self) -> str:
        return f"{self.name}_mess_{self.eval_split}_sem_seg"

    @property
    def eval_subset_register_name(self) -> Optional[str]:
        if self.eval_subset_n is None:
            return None
        return f"{self.name}_mess_{self.eval_split}_subset{self.eval_subset_n}_sem_seg"

    def shot_register_name(self, n: int) -> str:
        return f"{self.name}_mess_train_{n}shot_sem_seg"

    def class_json_path(self, datasets_root: str) -> str:
        """Relative (from CAT-Seg/) or absolute path to the auto-generated JSON."""
        return os.path.join(datasets_root, "mess", f"{self.name}.json")


# ─── Class lists (from MESS repo `CLASSES`, NOT CLASSES_OFFICIAL) ───────────

ATLANTIS_CLASSES = (
    "bicycle", "boat", "breakwater", "bridge", "building", "bus", "canal",
    "car", "cliff", "culvert", "cypress tree", "dam", "ditch", "fence",
    "fire hydrant", "fjord", "flood", "glaciers", "hot spring", "lake",
    "levee", "lighthouse", "mangrove", "marsh", "motorcycle",
    "offshore platform", "parking meter", "person", "pier", "pipeline",
    "pole", "puddle", "rapids", "reservoir", "river", "river delta", "road",
    "sea", "ship", "shoreline", "sidewalk", "sky", "snow", "spillway",
    "swimming pool", "terrain", "traffic sign", "train", "truck", "umbrella",
    "vegetation", "wall", "water tower", "water well", "waterfall", "wetland",
)

BDD100K_CLASSES = (
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
    "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
    "truck", "bus", "train", "motorcycle", "bicycle",
)

CHASE_DB1_CLASSES = ("others", "blood vessels")

FLOODNET_CLASSES = (
    "background", "building-flooded", "building-non-flooded", "road-flooded",
    "road-non-flooded", "water", "tree", "vehicle", "pool", "grass",
)

FOODSEG_CLASSES = (
    "background", "candy", "egg tart", "french fries", "chocolate", "biscuit",
    "popcorn", "pudding", "ice cream", "cheese butter", "cake", "wine",
    "milkshake", "coffee", "juice", "milk", "tea", "almond", "red beans",
    "cashew", "dried cranberries", "soy", "walnut", "peanut", "egg", "apple",
    "date", "apricot", "avocado", "banana", "strawberry", "cherry",
    "blueberry", "raspberry", "mango", "olives", "peach", "lemon", "pear",
    "fig", "pineapple", "grape", "kiwi", "melon", "orange", "watermelon",
    "steak", "pork", "chicken duck", "sausage", "fried meat", "lamb", "sauce",
    "crab", "fish", "shellfish", "shrimp", "soup", "bread", "corn", "hamburg",
    "pizza", "hanamaki baozi", "wonton dumplings", "pasta", "noodles", "rice",
    "pie", "tofu", "eggplant", "potato", "garlic", "cauliflower", "tomato",
    "kelp", "seaweed", "spring onion", "rape", "ginger", "okra", "lettuce",
    "pumpkin", "cucumber", "white radish", "carrot", "asparagus",
    "bamboo shoots", "broccoli", "celery stick", "cilantro mint", "snow peas",
    "cabbage", "bean sprouts", "onion", "pepper", "green beans", "French beans",
    "king oyster mushroom", "shiitake", "enoki mushroom", "oyster mushroom",
    "white button mushroom", "salad", "other ingredients",
)

ISAID_CLASSES = (
    "others", "boat", "storage tank", "baseball diamond", "tennis court",
    "basketball court", "running track field", "bridge", "truck or bus",
    "car", "helicopter", "swimming pool", "traffic circle", "soccer field",
    "air plane", "pier",
)

KVASIR_CLASSES = ("others", "tool")

MHP_V1_CLASSES = (
    "others", "hat", "hair", "sunglasses", "upper clothes", "skirt", "pants",
    "dress", "belt", "left shoe", "right shoe", "face", "left leg",
    "right leg", "left arm", "right arm", "bag", "scarf", "torso skin",
)

UAVID_CLASSES = (
    "others", "building", "road", "tree", "grass", "moving car", "parked car",
    "humans",
)

WORLDFLOODS_CLASSES = ("land", "water and flood", "cloud")

# PAXRay 4 binary variants
PAXRAY_LUNGS_CLASSES       = ("others", "lung")
PAXRAY_BONES_CLASSES       = ("others", "bones")
PAXRAY_MEDIASTINUM_CLASSES = ("others", "mediastinum")
PAXRAY_DIAPHRAGM_CLASSES   = ("others", "diaphragm")

CORROSION_CS_CLASSES = (
    "others",
    "steel with fair corrosion",
    "steel with poor corrosion",
    "steel with severe corrosion",
)

CWFID_CLASSES = ("ground", "crop seedling", "weed")

DEEPCRACK_CLASSES = ("concrete or asphalt", "crack")

PST900_CLASSES = (
    "background", "fire extinguisher", "backpack", "drill", "human",
)

SUIM_CLASSES = (
    "background (waterbody)",
    "human diver",
    "aquatic plants and sea-grass",
    "wrecks and ruins",
    "robots (auvs/rovs/instruments)",
    "reefs and invertebrates",
    "fish and vertebrates",
    "sea-floor and rocks",
)

ZEROWASTE_CLASSES = (
    "background or trash", "rigid plastic", "cardboard", "metal", "soft plastic",
)

# UDD5 (MESS-style, our custom adaptation — not in MESS paper)
UDD5_CLASSES = ("vegetation", "building", "road", "vehicle", "others")


# ─── Registry ───────────────────────────────────────────────────────────────

REGISTRY: List[MESSDatasetSpec] = [
    # ── MESS paper datasets (present on disk) ──────────────────────────────
    MESSDatasetSpec(
        name="atlantis",
        root=os.path.join(MESS_ROOT, "atlantis"),
        classes=ATLANTIS_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="jpg", gt_ext="png",
        background_class=255, coi="all",
        eval_subset_n=200,
    ),
    MESSDatasetSpec(
        name="bdd100k",
        root=os.path.join(MESS_ROOT, "bdd100k"),
        classes=BDD100K_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/val",
        eval_annotations="annotations_detectron2/val",
        eval_split="val",
        image_ext="jpg", gt_ext="png",
        background_class=255, coi="all",
        eval_subset_n=200,
    ),
    MESSDatasetSpec(
        name="chase_db1",
        root=os.path.join(MESS_ROOT, "CHASEDB1"),
        classes=CHASE_DB1_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="jpg", gt_ext="png",
        background_class=0, coi=(1,),
        notes="Only 8 train images — N-shot capped at 8.",
    ),
    MESSDatasetSpec(
        name="floodnet",
        root=os.path.join(MESS_ROOT, "FloodNet-Supervised_v1.0"),
        classes=FLOODNET_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="jpg", gt_ext="png",
        background_class=0, coi=tuple(range(1, 10)),
        eval_subset_n=200,
        notes="CoI = all non-background classes (deviates from MESS paper's flooded-only [1,3]).",
    ),
    MESSDatasetSpec(
        name="foodseg",
        root=os.path.join(MESS_ROOT, "FoodSeg103"),
        classes=FOODSEG_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="jpg", gt_ext="png",
        background_class=0,
        coi=tuple(range(1, 104)),
        eval_subset_n=400,
    ),
    MESSDatasetSpec(
        name="isaid",
        root=os.path.join(MESS_ROOT, "iSAID"),
        classes=ISAID_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/val",
        eval_annotations="annotations_detectron2/val",
        eval_split="val",
        image_ext="png", gt_ext="png",
        background_class=0,
        coi=tuple(range(1, 16)),
        eval_subset_n=200,
    ),
    MESSDatasetSpec(
        name="kvasir_instrument",
        root=os.path.join(MESS_ROOT, "kvasir-instrument"),
        classes=KVASIR_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="png", gt_ext="png",
        background_class=0, coi=(1,),
    ),
    MESSDatasetSpec(
        name="mhp_v1",
        root=os.path.join(MESS_ROOT, "LV-MHP-v1"),
        classes=MHP_V1_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="jpg", gt_ext="png",
        background_class=0,
        coi=tuple(range(1, 19)),
        eval_subset_n=200,
    ),
    MESSDatasetSpec(
        name="uavid",
        root=os.path.join(MESS_ROOT, "uavid"),
        classes=UAVID_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/val",
        eval_annotations="annotations_detectron2/val",
        eval_split="val",
        image_ext="png", gt_ext="png",
        background_class=0,
        coi=tuple(range(1, 8)),
        eval_subset_n=200,
    ),
    MESSDatasetSpec(
        name="worldfloods",
        root=os.path.join(MESS_ROOT, "WORLDFLOODS"),
        classes=WORLDFLOODS_CLASSES,
        # WorldFloods has dual modalities (rgb/ and irrg/). Default to rgb.
        train_images="images_detectron2/train/rgb",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test/rgb",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="png", gt_ext="png",
        background_class=255, coi="all",
        notes="RGB modality by default. IRRG variant not registered — add separately if needed.",
    ),

    # ── PAXRay: 4 binary sub-variants sharing the same images ──────────────
    MESSDatasetSpec(
        name="paxray_lungs",
        root=os.path.join(MESS_ROOT, "PAXRay"),
        classes=PAXRAY_LUNGS_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train/lungs",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test/lungs",
        eval_split="test",
        image_ext="png", gt_ext="png",
        background_class=0, coi=(1,),
    ),
    MESSDatasetSpec(
        name="paxray_bones",
        root=os.path.join(MESS_ROOT, "PAXRay"),
        classes=PAXRAY_BONES_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train/bones",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test/bones",
        eval_split="test",
        image_ext="png", gt_ext="png",
        background_class=0, coi=(1,),
    ),
    MESSDatasetSpec(
        name="paxray_mediastinum",
        root=os.path.join(MESS_ROOT, "PAXRay"),
        classes=PAXRAY_MEDIASTINUM_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train/mediastinum",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test/mediastinum",
        eval_split="test",
        image_ext="png", gt_ext="png",
        background_class=0, coi=(1,),
    ),
    MESSDatasetSpec(
        name="paxray_diaphragm",
        root=os.path.join(MESS_ROOT, "PAXRay"),
        classes=PAXRAY_DIAPHRAGM_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train/diaphragm",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test/diaphragm",
        eval_split="test",
        image_ext="png", gt_ext="png",
        background_class=0, coi=(1,),
    ),

    # ── Additional MESS datasets ───────────────────────────────────────────
    MESSDatasetSpec(
        name="corrosion_cs",
        root=os.path.join(MESS_ROOT, "Corrosion Condition State Classification"),
        classes=CORROSION_CS_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="jpg", gt_ext="png",
        background_class=0,
        coi=tuple(range(1, 4)),
    ),
    MESSDatasetSpec(
        name="cwfid",
        root=os.path.join(MESS_ROOT, "CWFID"),
        classes=CWFID_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="png", gt_ext="png",
        background_class=0,
        coi=tuple(range(1, 3)),
        default_eval_interval=2,
        notes="Only 39 train images — N-shot capped at 32; eval-interval=2 default.",
    ),
    MESSDatasetSpec(
        name="deepcrack",
        root=os.path.join(MESS_ROOT, "DeepCrack"),
        classes=DEEPCRACK_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="jpg", gt_ext="png",
        background_class=255, coi="all",
    ),
    MESSDatasetSpec(
        name="pst900",
        root=os.path.join(MESS_ROOT, "PST900_RGBT_Dataset"),
        classes=PST900_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="png", gt_ext="png",
        background_class=0,
        coi=tuple(range(1, 5)),
    ),
    MESSDatasetSpec(
        name="suim",
        root=os.path.join(MESS_ROOT, "SUIM"),
        classes=SUIM_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="jpg", gt_ext="png",
        background_class=0,
        coi=tuple(range(1, 8)),
    ),
    MESSDatasetSpec(
        name="cub_200",
        root=os.path.join(MESS_ROOT, "CUB_200_2011"),
        classes=CUB_200_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="jpg", gt_ext="png",
        background_class=0,
        coi=tuple(range(1, 201)),
        eval_subset_n=400,
        notes="5794 eval images, 201 classes — use subset400 for iteration speed.",
    ),
    MESSDatasetSpec(
        name="zerowaste",
        root=os.path.join(MESS_ROOT, "zerowaste-f-final"),
        classes=ZEROWASTE_CLASSES,
        train_images="images_detectron2/train",
        train_annotations="annotations_detectron2/train",
        eval_images="images_detectron2/test",
        eval_annotations="annotations_detectron2/test",
        eval_split="test",
        image_ext="png", gt_ext="png",
        background_class=0,
        coi=tuple(range(1, 5)),
        eval_subset_n=200,
        notes="Preprocessed to images_detectron2/ layout (lowercase .png, differs from upstream).",
    ),

    # ── UDD5: custom MESS-style (NOT in MESS paper) ────────────────────────
    MESSDatasetSpec(
        name="udd5",
        root=os.path.join(UDD_ROOT, "UDD", "UDD5"),
        classes=UDD5_CLASSES,
        train_images="train/src",
        train_annotations="train/gt",
        eval_images="val/src",
        eval_annotations="val/gt",
        eval_split="val",
        image_ext="JPG", gt_ext="png",
        background_class=4, coi=(0, 1, 2, 3),
        is_mess_paper=False,
        shot_permutation=UDD5_SEED42_PERM,
        notes="Custom MESS-style adaptation (GT already 0-indexed with 'others' at 4).",
    ),
]

# Name → spec lookup
BY_NAME = {s.name: s for s in REGISTRY}


def get(name: str) -> MESSDatasetSpec:
    if name not in BY_NAME:
        raise KeyError(
            f"Unknown dataset '{name}'. Available: {sorted(BY_NAME.keys())}")
    return BY_NAME[name]


def all_names() -> List[str]:
    return [s.name for s in REGISTRY]
