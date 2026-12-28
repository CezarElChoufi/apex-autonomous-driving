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
   which cars can be seen, even if only a corner sticks out, and where they are. For every
   second picture, another car is put close in front of us, because our driver never gets
   that close by itself.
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

Tested on 590 pictures of roads it was never trained on. *Found* means that it reported
something in the right direction, *well placed* that the distance was also right to within a
quarter.

| Distance | Found by ours | Found by YOLOX-S | Our distance off by | YOLOX-S distance off by |
|---|---:|---:|---:|---:|
| 0-15 m | 93% | **94%** | 2% | 20% |
| 15-30 m | **96%** | 86% | 1% | 12% |
| 30-50 m | **90%** | 44% | 2% | 8% |
| 50-80 m | **90%** | 16% | 3% | 8% |
| 80-120 m | **79%** | 3% | 4% | 3% |
| Straight ahead, up to 17 m | 96% | **100%** | 1% | 19% |

The last row is the most dangerous case and was missing until the first exam ended with a
crash. The network before that found only 58% of these cars, and only 29% at the right
distance. YOLOX-S found all of them even then.

Ours needs about 8 ms per picture, YOLOX-S about 90 ms on the same processor. Ours reported three
cars that were not there in about 100 pictures. YOLOX-S found only 9 cars beyond 80 m, so its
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
| **Our camera and network, second exam** | 400-419 | **73** | **0** |

The first exam ended with a collision. Because roads 300-319 were then used to look for the
reason, they cannot serve as a test any more: the second exam used new ones. Both exams ran
on a laptop with a small graphics card (NVIDIA MX350).

| Second exam | Passed | Collisions |
|---|---:|---:|
| Bends, no traffic | 20 of 20 | 0 |
| Dense traffic | 17 of 20 | 0 |
| Ramps, cars join and leave | 19 of 20 | 0 |
| Traffic | 17 of 20 | 0 |

The failed drives reached the end, but were outside a limit for comfort: cornering a little too
fast (up to 3.9 m/s², 3.5 allowed) or braking too hard (up to 7.8 m/s², 5 allowed).

How to read this:

- **The camera costs little.** 73 against 75 drives with simulated sensors on the same roads is
  too small a difference to mean anything.
- **65 and 73 cannot be compared directly.** The new roads are a little easier: the simulated
  sensors also passed more of them (75 instead of 68).
- **No collision in 80 drives does not mean never.** It could still be as many as one in 27
  (with 95% certainty).

### Why it crashed

The crash was on road 304 with ramps, after 12 seconds. The same road was driven again on the
development computer with everything recorded. There was no crash there, but almost one:

1. A car swerves into our lane, 11 m in front of us, and stops its sideways movement there.
2. The network sees it, but is unsure for two seconds (0.13 to 0.48, and 0.5 was needed).
   **Of 3,282 training pictures, only 2 showed a car straight ahead within 12 m**, because the
   pictures were made by our own careful driver, who never gets that close.
3. The tracker lets the car glide on to the left in its mind, and refuses the few right
   answers as impossible. It then forgets the car.
4. For two seconds our car knows nothing of the car right in front of it, and accelerates.

The test of the network had not shown this either: it had no such picture. Three changes:

| Change | What it does |
|---|---|
| Staged pictures | After every picture, another car is put close in front of us for one more. This is done for training and for testing |
| Faint answers | An unsure answer cannot reveal a new car, but it keeps a car that we already know (the idea of ByteTrack) |
| The tracker expects swerving | It was tuned in the 2D world, where cars change lanes gently |

Replaying the recorded seconds shows that the last two are only good together: with neither,
or with only one of them, the car in front is lost for almost two seconds; with both, never.
These seconds are now one of the tests. On the laptop where the crash happened, the same road is
now completed. It still counts as failed there, with braking at 7.3 m/s²: the other car cuts in
close and much slower, and the simulated sensors brake just as hard.

### The blind corner

This was found first, and for a while it was thought to be the reason. It was not: road 304
goes exactly the same with and without the fix. But it was a real weakness. The camera was responsible for every car up to 42° to either side, and all other sensors were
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

This fix does not make the car smoother: before it, 24 of these 300 drives braked harder than
allowed, and after it 27. With the changes above added, it is 20, still without a collision.

The imitation exaggerates: it loses cars for longer than the real camera does. In 11 drives
with the real camera, a car at that corner was unknown for only 1% of the time.

## What testing found

| Found by | Problem | Fix |
|---|---|---|
| Test on the laptop: 46% of the cars 50-80 m away found, instead of about 80% | Computers without a graphics card draw the sun's shadows wrongly, so the network had only seen dark roads | Switch those shadows off, and vary the light in training |
| Replaying drives: tracked cars typically 1.6 m from where they really were, and mostly too near while speeding up | The car's nose dips and rises by up to 1°, and the camera with it | Stabilise the picture with the motion sensor, as phones do, and train on such pictures: 0.7 m on the same road |
| Thinking about the live view | The orange frames drawn for people were also visible to the car's own camera, so its network could have cheated | Hide them from all sensors, with a test |
| Camera check on the laptop: only 55% found at 50-80 m, and 50% on the development computer too | The camera that makes the labels looked through hills. 9% of the cars in the training labels could not be seen by anyone | Draw the hills for that camera too, correct all labels, train again, and test it. The network saw about as well as before, but the marks became fair: 88% at 50-80 m instead of 78% |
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
python -m apex showreel                                # short upright video for social media
python -m apex evaluate3d --first-seed 400 --sensors camera   # the final test; can be interrupted
```

The showreel puts scenes of two drives together; `configs/showreel.toml` says which, and holds
every word. Both are really driven by camera, and if one ends before its scene is over, there
is no video. The orange frames stand where the car believes the others are. Their size is taken
from the simulator, because the network does not estimate it.
