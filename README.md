# Microduck dance

[Microducks](https://github.com/pollen-robotics/microduck_rl) are super duper cute. I wanted to teach them something I've been trying to learn myself: dancing.

Turns out, despite their lack of arms, they're great dancers!

![Five dances](preview.gif)

Here they are doing five Fortnite dances in simulation. None of it is animated: it's all physics in MuJoCo, with the real robot's weight and motors, and they have to keep their own balance.

Instructions below on how you can use these / add your own!

## Quick start

```sh
bash setup.sh                    # needs git, ffmpeg and uv
source microduck_rl/.venv/bin/activate
python -m duck_dance griddy      # saves a video in out/
```

The dances are `griddy`, `take_the_l`, `fancy_feet`, `bunny_hop` and `headbanger`.

## How it works

- **Griddy, Take the L and Bunny Hop:** reinforcement learning. One policy per dance, trained with PPO on 4,096 ducks in parallel to track a reference motion without falling over. Mass, friction, battery voltage and motor delay are randomized, and they get shoved around.
- **Fancy Feet:** smooth joint curves on top of Pollen's pretrained balance policy, fitted to the clip with the cross-entropy method. The fitting code is not included.
- **Headbanger:** Claude Fable 5.2, by hand.

## Using the dances

They're all in `dances/` and `learned/`. The three RL policies are ONNX files that run at 50 Hz, with the same observations and actions as Pollen's own. The beat goes in where the walking commands normally would; `NetworkDancer` in `duck_dance/performers.py` shows how.

I haven't tried any of them on a real duck yet. And the earliest they ship now is unfortunately after June :(

## Adding your own

Write a few poses on the beat in `dances/my_dance.json`. This is a side kick:

```json
{"title": "My Dance", "bpm": 75, "beats": 16, "loop": 1, "poses": [
  {"beat": 0, "left_foot": {"up": 5, "out": 3}, "lean": -14},
  {"beat": 0.25},
  {"beat": 0.5, "right_foot": {"up": 5, "out": 3}, "lean": 14},
  {"beat": 0.75}
]}
```

Turn it into a reference motion, and watch the film it makes. It warns you about anything a duck can't do:

```sh
python -m training.draw my_dance
```

Then train a policy on an NVIDIA GPU. Mine took about an hour each on a rented RTX 4090, for a dollar or two:

```sh
python -m training.train my_dance
```

Copy the `.onnx` from `runs/` to `learned/my_dance.onnx`, add `"network": "my_dance.onnx"` to your dance, and it works like the others.

The top of `training/draw.py` lists everything a pose can do, jumps included. If that's not enough, `training/examples/` has the code behind Griddy, Take the L and Bunny Hop.

## Credits

- [Pollen Robotics](https://github.com/pollen-robotics) for Microduck, its simulator and its balance policies.
- [mjlab](https://github.com/mujocolab/mjlab) for the training framework.

The code is MIT licensed. Microduck's 3D models are CC BY-NC-SA 4.0, and so is the picture above. Fortnite and its dances belong to Epic Games, who have nothing to do with this.
