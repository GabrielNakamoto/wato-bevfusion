# 2026-11-26 — class parity evaluation (5 classes)

`walkway`, `ped_crossing` and `carpark_area` are now populated, so the EVE
numbers are comparable to nuScenes instead of being averaged over whatever the
lanelet maps happened to support.

Sources: OSM `footway|path|pedestrian|steps|cycleway` (5,203 + 418 + 29 + 237 +
376 ways), OSM `amenity=parking` (921 polygons), City of Waterloo Sidewalks
(17,111 centrelines, buffered 1.8 m) and Trails (4,325). Municipal data was
EPSG:26917 (NAD83) and OSM 4326; both are converted to **WGS84 UTM 17N** to
match the IMU, and the conversion was verified against a known landmark
(Dana Porter Library -> 536,997 / 4,813,078, correct to a few metres).

## Per-class, same classes as nuScenes (iou@max)

| class | nuScenes val (epoch_22) | EVE 105 frames (camera-only) |
|---|---|---|
| drivable_area | 0.7348 | **0.387** |
| ped_crossing | 0.3498 | 0.000 |
| walkway | 0.4537 | **0.070** |
| divider | 0.3190 | 0.042 |
| carpark_area | 0.3419 | 0.007 |
| **5-class mean** | **0.4398** | **0.1012** |

(stop_line is excluded: nuScenes 0.2315, but our lanelet maps give **zero**
stop-line frames in this sample.)

## What this says

The big-area class transfers at ~53% of its in-domain quality (0.387 vs 0.735).
Every small/structured class collapses: crossing 0.00, carpark 0.007, divider
0.042. So the model is learning "where is the road" on our data and essentially
nothing else.

Caveat that matters for walkway: our walkway GT is OSM footpaths/paths, while
nuScenes walkway is sidewalk polygons. Different ontology, so 0.070 is partly a
label-definition mismatch, not pure model failure. Same for carpark (OSM parking
polygons vs nuScenes carpark semantics). drivable and divider are the two
classes where the comparison is fair.

The 3-class number previously quoted (0.131) was flattering because walkway and
carpark were silently dropped. Use 0.1012 as the real 5-class figure.

Still to do: re-run on the pose-fixed suite (queued, waiting on the WATcloud
cluster drain) — these 105 frames still carry the once-per-bag pose bug.
