# Flex Run Watcher workshop

Build an agentic watcher for an Opentrons Flex running a dye serial dilution protocol:
spot when the robot gets it wrong, and decide what to do next.

- **Workshop guide:** https://michaelraspuzzi.github.io/memos/flex-run-watcher-workshop.html
- **Data pack (91 MB, runs, videos, photos):** https://drive.google.com/drive/folders/1PdsGehavLwI4ZO88Ed0t91_K8RpI4Ba8
- **What's in the data:** [PACK_README.md](PACK_README.md)

This repo holds the code: starter scripts, the protocol, and every team's work.
The data stays on Drive, so unzip the pack next to this repo and point the starters at it.

## Get set up

```bash
git clone https://github.com/michaelraspuzzi/flex-run-watcher-workshop
cd flex-run-watcher-workshop
unzip ~/Downloads/flex-run-watcher-pack.zip
mv pack/runs . && mv pack/tips/photos tips/ && rm -rf pack
python3 starter/catch_respond.py
```

## Share your work (anyone can contribute)

1. Click **Fork** at the top of this page.
2. Add a folder `teams/<your-team-name>/` with your code and a short `NOTES.md`
   (what you tried, what worked, what didn't). Copy `teams/example-team/` to start.
3. Commit, push to your fork, and open a **pull request** to this repo.
   We merge every team's pull request.

No git? Use the GitHub website: in your fork, open `teams/`, click **Add file → Upload files**,
then **Contribute → Open pull request**.

Please don't commit the data pack, videos or API keys.
Hand your prediction CSVs to the host for scoring, as the guide explains.

## Folders

```
starter/    one starter per track (Count, Catch & Respond, Make more data); each runs as is
protocol/   serial_dilution.py, the exact protocol every recorded run used
tips/       train labels and the C1 hole grid (photos are in the data pack)
teams/      your work goes here
```
