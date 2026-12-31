# Most Confident Familiar Misclassifications (`results/confused_images_grid.png`)

Visual inspection notes for the top 8 highest-confidence wrong argmax predictions on the familiar test split (`C1_seed44`):

| # | True (source) | Pred (conf, score, decision) | Observed cause |
|---|---|---|---|
| 1 | `cow` (`inaturalist`) | `horse` (`0.90`, `0.768`, `skip`) | **Pose / look-alike:** smooth reddish-brown grazing cow with head lowered in a horse-like side silhouette |
| 2 | `chicken` (`inaturalist`) | `cat` (`0.90`, `0.733`, `skip`) | **Look-alike / breed rarity:** fluffy white Silkie chicken curled in a wooden nest box resembles a fluffy white cat |
| 3 | `cow` (`mendeley`) | `goat` (`0.89`, `0.747`, `skip`) | **Dataset preprocessing / framing:** tight rotated Roboflow crop with black triangular corner padding showing only a calf face |
| 4 | `sheep` (`mendeley`) | `goat` (`0.87`, `0.698`, `skip`) | **Dataset preprocessing / look-alike:** tight sheared/rotated close-up face without woolly body context |
| 5 | `horse` (`rapidata`) | `cow` (`0.84`, `0.684`, `skip`) | **Look-alike / framing:** two bulky brown draft horses side by side with thick torsos and heavy necks; watermark bar at bottom |
| 6 | `sheep` (`mendeley`) | `goat` (`0.83`, `0.795`, `skip`) | **Dataset preprocessing / look-alike:** tight top-down rotated face crop hiding woolly body |
| 7 | `sheep` (`rapidata`) | `horse` (`0.83`, `0.676`, `skip`) | **Occlusion / unusual appearance:** sheep wearing bright yellow coats on a racetrack/leash (costume hides fleece) |
| 8 | `dog` (`inaturalist`) | `horse` (`0.82`, `0.595`, `skip`) | **Aspect ratio / look-alike:** tall narrow frame heavily letterboxed; two long-legged standing dogs reflected in water |

*(Note: Mendeley's Roboflow rotation/shear + tight cropping accounts for 3 of the top 8 confident mistakes.)*
