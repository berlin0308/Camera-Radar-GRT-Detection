# Appendix: RDS-HQ / Cosmos → nuScenes label mapping and class counts

## How counts were computed

- **Cosmos (`cosmos_drive_dreams`) — raw `object_type`:**  
  Every `*.all_object_info.json` in `all_object_info/*.tar` was parsed; each **object entry in each frame** is counted once. The same physical instance reappears across consecutive frames, so totals are **frame-level annotation instances** (not unique track IDs).  
  Source file (regenerate with `python OpenPCDet/tools/count_cosmos_all_object_types.py`):

  `data/cosmos_drive_dreams/cosmos_object_type_counts_raw.json`

- **Cosmos — OpenPCDet infos (`cosmos_infos_*.pkl`):**  
  Counts are **after** `create_cosmos_infos.py` filtering and `COSMOS_TO_NUSCENES_TYPE` mapping (current code on the machine that built the pkl). Only boxes that pass the script are included.

- **nuScenes long-tail fire (`nuscenes_longtail_fire`):**  
  Counts are from `gt_names` in `longtail_fire_infos_train.pkl` / `longtail_fire_infos_val.pkl` (already nuScenes-style names). Same **per-frame box** semantics as standard nuScenes infos.

---

## Table 1 — Cosmos raw `object_type` → suggested nuScenes class

| Raw `object_type` (RDS-HQ / Cosmos) | Suggested nuScenes class | Raw count (all clips, all frames)¹ |
|------------------------------------|---------------------------|-------------------------------------|
| Automobile | car | 46,505,833 |
| Person | pedestrian | 2,618,469 |
| Heavy_truck | truck | 2,363,884 |
| Trailer | trailer | 1,201,014 |
| Protruding_object | *policy*² | 881,537 |
| Bus | bus | 242,516 |
| Rider | *policy*³ | 222,201 |
| Other_vehicle | *policy*⁴ | 130,143 |
| Animal | *exclude or policy*⁵ | 32,055 |
| Stroller | *exclude or policy*⁵ | 19,281 |
| Train_or_tram_car | *policy*⁶ | 6,808 |
| Trolley_bus | bus | 594 |
| **Total raw instances** | — | **54,224,335** |

¹ From `cosmos_object_type_counts_raw.json` (5,843 clip tars under `all_object_info/`).

² Not a nuScenes class verbatim; common choices: drop, or map to `barrier` only if your definition matches static obstacles.

³ nuScenes splits two-wheelers; typical choice: map all `Rider` → `bicycle` or → `motorcycle`, and state it explicitly.

⁴ Often mapped to `car` if generic passenger vehicles; or dropped if ambiguous.

⁵ No direct nuScenes class; usually **excluded** from training/eval.

⁶ Rare; often dropped or mapped to `bus` with a disclaimer.

**Current code note:** `create_cosmos_infos.py` maps only a subset (e.g. `Automobile`→`car`, `Trailer`→`trailer`, `Bus`→`bus`). Types such as `Heavy_truck`, `Person`, `Rider`, … are **skipped unless you extend the dictionary**, which is why older pkls showed almost only `car` / `trailer` in val.

---

## Table 2 — Cosmos OpenPCDet infos (after `create_cosmos_infos.py`)

Dataset root: `data/cosmos_drive_dreams/`.

| Split | Samples in pkl | Class (mapped) | Box count (sum of `gt_names`) |
|-------|----------------|----------------|------------------------------|
| train | 2,480 | car | 54,746 |
| train | 2,480 | trailer | 1,959 |
| train | 2,480 | bus | 100 |
| val | 498 | car | 13,148 |
| val | 498 | trailer | 268 |

*Regenerate infos after changing the mapping:*  
`python OpenPCDet/tools/create_cosmos_infos.py --data_path /path/to/cosmos_drive_dreams`

---

## Table 3 — `nuscenes_longtail_fire` (infos pkl)

Root: `data/nuscenes_longtail_fire/`.

| Split | Samples in pkl | Class | Box count |
|-------|----------------|-------|-----------|
| train | 154 | car | 2,298 |
| train | 154 | trailer | 143 |
| val | 27 | car | 293 |
| val | 27 | trailer | 29 |
| **train+val** | **181** | car | **2,591** |
| **train+val** | **181** | trailer | **172** |

Only `car` and `trailer` appear in these infos. If your project previously had a larger split (e.g. more samples in the pkl), regenerate or restore the pkl and rerun the same counting script:

```bash
python3 -c "
import pickle
from pathlib import Path
from collections import Counter
base = Path('data/nuscenes_longtail_fire')
for name in ['longtail_fire_infos_train.pkl', 'longtail_fire_infos_val.pkl']:
    with open(base / name, 'rb') as f:
        infos = pickle.load(f)
    c = Counter()
    for info in infos:
        for n in info.get('gt_names', []):
            c[str(n)] += 1
    print(name, 'samples', len(infos), dict(c))
"
```

---

## nuScenes 10-class checklist (BEVFusion)

For classes **never** present in your mapped GT, official mAP/NDS averages are misleading; report **per-class AP** and **subset means** (e.g. vehicle-only) where appropriate.

| nuScenes class | In Cosmos raw (via mapping above) | In longtail_fire pkls (current) |
|----------------|-----------------------------------|----------------------------------|
| car | Yes (`Automobile`, …) | Yes |
| truck | Yes (`Heavy_truck`) | No |
| bus | Yes | No |
| trailer | Yes | Yes |
| construction_vehicle | Only if `Construction` appears in your tars | No |
| pedestrian | Yes (`Person`) | No |
| bicycle / motorcycle | Only via `Rider` / `Cyclist` / … if mapped | No |
| barrier / traffic_cone | Only if you map `Protruding_object` / extras | No |

---

*Generated from repository statistics; re-run the scripts above after changing data or mapping.*
