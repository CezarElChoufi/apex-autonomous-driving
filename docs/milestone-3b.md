# Milestone 3, part B: computer vision on real footage

Everything before this ran on simulated data. Here a camera pipeline is tested on real
recorded drives, with the recording car's own radar as the reference.

**Exit criterion for Milestone 3:** at least one genuine perception pipeline is evaluated
on its own and connected where feasible. **Met:** the pipeline is evaluated below, and it
feeds the same tracker (`src/apex/perception.py`) that the simulated car drives with. It
cannot steer the simulated car yet, because our simulator produces no camera images.

## The pipeline

1. **Find cars** (`src/apex/vision.py`). YOLOX-S, a compact neural network that others
   trained, marks vehicles in each image. We did not train it.
2. **Judge distance** (our own work). The further away a car is, the smaller it looks.
   We use the area of the box and the size of a typical car.
3. **Find the driving direction** (our own work). The camera is not mounted perfectly
   straight, so we work out from the recorded motion which pixel we are driving towards.
4. **Track** (our own work). One image says nothing about speed. The tracker compares
   successive images while accounting for our own movement.

## The data

[comma2k19](https://github.com/commaai/comma2k19) by comma.ai: real drives in California
with video, radar, speed and motion sensors. One "dev" minute was used to build and tune
the pipeline. Three "test" minutes from other days were chosen by date alone and used
**once**, after everything was frozen.

## Results

For moving cars up to 60 m ahead (speed: up to 40 m). The targets were set before any
accuracy was measured.

| | Target | Dev: city, mist | Test 1: motorway, day | Test 2: motorway, **night** | Test 3: motorway, dense traffic |
|---|---:|---:|---:|---:|---:|
| Cars found | at least 90% | 97.8% | 99.6% | **41.0%** | 96.9% |
| Distance error (median) | at most 10% | 4.5% | 7.0% | **11.1%** | **14.7%** |
| Speed error after tracking (RMS) | at most 1.5 m/s | 1.20 | 1.44 | **2.02** | 0.91 |
| Result | | pass | **pass** | **fail** | **fail** |

**One of three unseen drives passes.** The dev result is better than the test results, as
expected: that is what tuning on it does, and why separate test drives matter.

### Why it fails

- **At night** the network finds few cars. Many are only a pair of tail lights, and it was
  trained mostly on ordinary photos. The radar still sees them, which is why real cars
  combine several sensors.
- **Cars to the side look too close.** Straight ahead, the typical distance error is 2 to
  11%. To the side it reaches 27%, because the box also contains the car's flank and
  looks bigger. Combining width and height reduces this but does not remove it.
- **Not all cars are the same size.** We assume a typical one.

The settings were not adjusted after seeing the test drives. Doing so would turn them into
training data, and an improved version would need new, unseen drives.

### Speed

The network needs 0.146 s per image on the laptop (Core i7-1165G7, without using the
graphics card). That is about 7 images per second, not the 20 that the recording has. The analysis
is therefore done offline and is not real-time.

The laptop gave exactly the same accuracy on the dev drive as our Linux environment.

## Reproduce

```powershell
python scripts\download_data.py --test
python -m apex vision dev --video
python -m apex vision test1
python -m apex vision test2 --video
python -m apex vision test3
```

The first run on each drive takes a few minutes. The boxes are then saved.

## Limits of this evaluation

- **The radar is not perfect either.** It has errors of its own and can miss cars.
- **False alarms are not counted**, because the radar cannot confirm that something is
  *not* a car. That needs hand-labelled data.
- **Only cars moving in our direction** are compared. Parked and oncoming cars are not.
- **Four minutes of one car and one camera** are a small sample.
- Some drives contain too few cars straight ahead to judge every distance.

## Sources and licences

- comma2k19: H. Schafer, E. Santana, A. Haden, R. Biasini, "A Commute in Data: The
  comma2k19 Dataset", 2018. MIT License.
- YOLOX-S from the [OpenCV Model Zoo](https://huggingface.co/opencv/object_detection_yolox),
  Apache License 2.0.

Neither is included in this repository. `scripts/download_data.py` fetches them from the
original sources.
