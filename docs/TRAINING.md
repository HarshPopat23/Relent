# Train your own clip model

Relent chooses where a clip starts and stops with a small local model. You can teach that model with good examples, and then use it for free on your own PC. This is an experiment: nobody knows yet how much better it gets.

## 1. Add videos and make examples

Put the videos in two folders: 10 or more to learn from, and about 5 only for the test. Stop the server of Relent first.

```powershell
python scripts/add_videos.py test D:\videos\test
python scripts/add_videos.py train D:\videos\train
```

The videos of the first folder are written to `data/test_videos.json` and never get into the training. Relent plays the videos from their folder, so do not move them.

Relent uses three sources, and all of them stay on your computer:

| Source | What you do |
| --- | --- |
| The label page | `python scripts/label_clips.py data/my_clips`, then open `label_clips.html` and correct the clips |
| Your choices in the app | Pick another version of a clip, or move its first or last line, and press Apply |
| Short videos | Add a long video and a short one that a person cut from it. Relent finds the place |

Use videos that you may use, and not the test videos of `review_*`. Aim for 300 good clips from 30 videos or more. Clips from "Find with Claude", and clips that Claude repaired, are never used for training.

Relent suggests clips of 30 seconds and of 1 minute. Correct both kinds. A clip that you apply and then undo is not used.

`SAVE_CHOICES=false` in `.env` stops saving your choices. Deleting a project also deletes its choices.

## 2. Make the test

```powershell
python scripts/label_clips.py data/test_clips --test
```

Open `data/test_clips/label_clips.html`. Mark every line where a good clip can start, and every line where it can end. The page saves `tests.json`. Put it in `data/test_clips`, and score the models that you use now:

```powershell
python scripts/topic_test.py data/test_clips data/test_clips/tests.json
python scripts/versions_test.py data/test_clips/before data/test_clips/tests.json data/test_clips/results.json
```

## 3. Make the training files

```powershell
python scripts/make_training.py labels_train.json
```

This writes everything to `data/training`, and Git ignores that folder. Videos are for learning or for checking, and never for both.

## 4. Train

You need an NVIDIA GPU with about 10 GB of memory for the 4B model, or about 22 GB for 9B. Open `relent_training.ipynb` in Google Colab, or run this on another computer in the folder with the files:

```bash
pip install unsloth
python train.py --keep progress
```

`--keep` saves the progress in that folder. The notebook puts it on your Google Drive. When Colab stops, start the same cells again and the training goes on from the last save. It is finished when you see `DONE`. In Colab the transcripts go to a computer of Google, so use only public videos there.

## 5. Use the model

```powershell
python scripts/add_model.py model.gguf relent-clip qwen3.5:4b
```

If Ollama cannot load the file, the script takes out a block that Relent does not use and tries again. Test the model before you use it, with the same requests as before:

```powershell
$env:EDGE_MODEL = "relent-clip"; $env:EDGE_MODE = "trained"; $env:READ_MODEL = "qwen3.5:9b"
python scripts/versions_test.py data/test_clips/after data/test_clips/tests.json data/test_clips/results.json --again data/test_clips/before/versions.json
```

When it is clearly better than `before`, set `EDGE_MODEL=relent-clip`, `EDGE_MODE=trained` and `READ_MODEL=qwen3.5:9b` in `.env` and restart Relent.
