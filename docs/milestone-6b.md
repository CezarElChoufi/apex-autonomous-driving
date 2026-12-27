# Milestone 6, part B: driving by camera

**Goal:** the car sees all cars in front of it with its own camera and a neural network that
we trained ourselves, and it is tested as strictly as the driver with simulated sensors.

![What our car sees: every frame and distance comes from our network](images/camera.jpg)

## Why our own network

Milestone 3b used YOLOX-S, a network that others trained on photos. It is good at finding
cars that are near, but for driving it has three weaknesses: it misses small, distant cars,
it does not say how far away a car is, and it is slow without a graphics card.

Ours does only one job, so it can be small: about 700,000 numbers instead of 9 million.

## How it works

1. **Pictures without hand labelling** (`world3d/pictures.py`). Our driver drives along
   random roads in the 3D world and the camera takes a picture twice per second. A second,
   invisible camera sees every car in a colour of its own. So the simulator knows exactly
   which cars can be seen, even if only a corner sticks out, and where they are.
2. **The network** (`learning/network.py`). It looks at the whole picture at once and answers
   for every patch of 4 by 4 pixels: is this the middle of a car, how far away is it, which
   way does it point, **and how sure am I?**
3. **Training** (`learning/training.py`). Show it pictures, compare the answers with the
   truth, and adjust the numbers a little, a few thousand times. Light and colours are varied,
   so that it does not rely on them.
4. **Driving** (`world3d/eyes.py`). Each answer goes to the same tracking as before, together
   with its doubt. The tracking works out from many pictures how fast the cars move,
   because a single picture cannot show that. Planning and control are unchanged.

## Separate sets of roads

| Used for | Roads (random seeds) |
|---|---|
| Training | 1000 and up |
| Testing the network | 3000-3099 |
| Adjusting the tracking to the camera | 3100-3199 |
| First exam of the whole car, afterwards used to find the mistake | 300-319 |
| Second exam of the whole car | 400-419 |

## The network alone

Tested on 350 pictures of roads it was never trained on. *Found* means that it reported
something in the right direction, *well placed* that the distance was also right to within a
quarter.

| Distance | Found by ours | Found by YOLOX-S | Our distance off by | YOLOX-S distance off by |
|---|---:|---:|---:|---:|
| 0-15 m | 82% | **90%** | 3% | 21% |
| 15-30 m | **97%** | 88% | 1% | 12% |
| 30-50 m | **89%** | 39% | 2% | 7% |
| 50-80 m | **88%** | 19% | 3% | 8% |
| 80-120 m | **83%** | 5% | 5% | 3% |

Ours needs about 8 ms per picture, YOLOX-S about 90 ms on the same processor. Ours reported one
car that was not there in about 100 pictures. YOLOX-S found only 9 cars beyond 80 m, so its
distance error there says little. The comparison is not completely fair:
YOLOX-S has never seen pictures from this 3D world. But training for the job is exactly what
one would do in practice.

YOLOX-S does not state any distance. Here it is worked out from where the car touches the
road, as in Milestone 3b.

## The whole car

The test: 80 drives on new roads in all four scenarios, with the limits of
[Milestone 6](milestone-6.md). The same roads are driven with simulated sensors, to see what
the camera costs.

| 80 drives each | Roads | Passed | Collisions |
|---|---|---:|---:|
| Simulated sensors | 300-319 | 68 | 0 |
| Our camera and network, first exam | 300-319 | 65 | **1** |
| Simulated sensors | 400-419 | 75 | 0 |
| Our camera and network, second exam | 400-419 | not tested yet | |

The first exam ended with a collision. Looking for the reason led to a blind corner, described
below. Because roads 300-319 were used for that, they cannot serve as a test any more: the
second exam uses new ones.

### The blind corner

The camera was responsible for every car up to 42° to either side, and all other sensors were
ignored there. But a car next to our front bumper, 6 m ahead and one lane across, is at 35°,
where the edge of the picture cuts it off. Of close cars that are wholly in the picture, the
network finds 93%; of those cut off, 51%. So a car could disappear at the worst place: our car
then guessed where it was, or forgot it and changed lanes.

Now the corner sensors are responsible for every car that is not wholly in the picture, as
the overlapping sensors of real cars are. What this changed:

| Test | Before | After |
|---|---:|---:|
| 300 drives with an imitated camera that misses cars as often as the real one: collisions | 5 | 0 |
| Road 303 in dense traffic with the real camera: hardest braking in the first 17 s | 6.9 m/s² | 2.8 m/s² |

The fix does not make the car smoother. Before and after it, about one drive in twelve with the
imitated camera brakes harder than allowed.

The imitation exaggerates: it loses cars for longer than the real camera does. In 11 drives
with the real camera, a car at that corner was unknown for only 1% of the time.

## What testing found

| Found by | Problem | Fix |
|---|---|---|
| Test on the laptop: 46% of the cars 50-80 m away found, instead of about 80% | Computers without a graphics card draw the sun's shadows wrongly, so the network had only seen dark roads | Switch those shadows off, and vary the light in training |
| Replaying drives: tracked cars typically 1.6 m from where they really were, and mostly too near while speeding up | The car's nose dips and rises by up to 1°, and the camera with it | Stabilise the picture with the motion sensor, as phones do, and train on such pictures: 0.7 m on the same road |
| Thinking about the live view | The orange frames drawn for people were also visible to the car's own camera, so its network could have cheated | Hide them from all sensors, with a test |
| Camera check on the laptop: only 55% found at 50-80 m, and 50% on the development computer too | The camera that makes the labels looked through hills. 9% of the cars in the training labels could not be seen by anyone | Draw the hills for that camera too, correct all labels, train again, and test it. The network sees about as well as before, but now the marks are fair: 88% at 50-80 m instead of 78% |
| Replaying drives | A third of the reported cars were not there, or in the wrong place | Demand more certainty, and more pictures before believing in a car |

## Known limits

- **Only the view ahead comes from the camera.** Cars beside and behind us, cars cut off by the
  edge of the picture, our own motion and the lanes still come from simulated sensors.
- **One simulated world.** The network has only seen MetaDrive's roads and its few car models,
  by day and in good weather. It would not work on real pictures. The tests on real footage
  are in [Milestone 3b](milestone-3b.md).
- **Cars mostly hidden behind another car** are rarely found. In a queue, our car knows the one
  in front but not the ones before it.

## Do it yourself

```powershell
python -m pip install -r requirements-training.txt     # PyTorch, only for training
python -m apex make-pictures                           # about 1 hour with a graphics card
python -m apex train-camera                            # a few hours
python -m apex test-camera --compare                   # against YOLOX-S
python -m apex drive3d traffic --sensors camera --window
python -m apex drive3d traffic --sensors camera --video
python -m apex evaluate3d --first-seed 400 --sensors camera   # the final test; can be interrupted
```
