# Train your own clip model

Relent chooses where a clip starts and stops with a small local model. You can teach that model with good examples, and then use it for free on your own PC. This is an experiment: nobody knows yet how much better it gets.

## 1. Make examples

Relent uses three sources, and all of them stay on your computer:

| Source | What you do |
| --- | --- |
| The label page | `python scripts/label_clips.py label_folder`, then open `label_clips.html` and correct the clips |
| Your choices in the app | Pick another version of a clip, or move its first or last line, and press Apply |
| Short videos | Add a long video and a short one that a person cut from it. Relent finds the place |

Use videos that you may use, and not the test videos of `review_*`. Aim for 300 good clips from 30 videos or more. Clips from "Find with Claude", and clips that Claude repaired, are never used for training.

`SAVE_CHOICES=false` in `.env` stops saving your choices. Deleting a project also deletes its choices.

## 2. Make the training files

```powershell
python scripts/make_training.py labels_train.json
```

This writes everything to `data/training`, and Git ignores that folder. Videos are for learning or for checking, and never for both.

## 3. Train

You need an NVIDIA GPU with about 10 GB of memory for the 4B model, or about 22 GB for 9B. Open `relent_training.ipynb` in Google Colab, or run this on another computer in the folder with the files:

```bash
pip install unsloth
python train.py --try
python train.py
```

Always do the trial first. In Colab the transcripts go to a computer of Google, so use only public videos there.

## 4. Use the model

```powershell
python scripts/add_model.py model.gguf relent-clip qwen3.5:4b
```

Test it before you use it, with the same requests as the other models:

```powershell
python scripts/edges_test.py label_folder review_54/tests.json review_54/results.json trained:relent-clip
```

When it is better, set `EDGE_MODEL=relent-clip`, `EDGE_MODE=trained` and `READ_MODEL=qwen3.5:9b` in `.env` and restart Relent.
