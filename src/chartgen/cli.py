"""chartgen command line."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="chartgen", description="Clone Hero pro-drums chart generation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("manifest", help="page through enchor.us and record pro-drums charts")
    m.add_argument("--all", action="store_true", help="include charts whose drums are not reviewed")
    m.add_argument("--delay", type=float, default=1.5)

    d = sub.add_parser("download", help="download .sng packages listed in the manifest")
    d.add_argument("--limit", type=int)
    d.add_argument("--delay", type=float, default=2.0)
    d.add_argument("--all-versions", action="store_true", help="keep several charts of the same song")

    b = sub.add_parser("build", help="separate, align and featurise downloaded packages")
    b.add_argument("--limit", type=int)
    b.add_argument("--shard", default="0/1", help="i/n: process every n-th package, starting at i")

    t = sub.add_parser("train", help="supervised pretraining (imitation of human charts)")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--no-adtof-init", action="store_true")
    t.add_argument("--out", default="sft.pt")
    t.add_argument("--resume", action="store_true", help="continue from the last completed epoch")

    r = sub.add_parser("rl", help="GRPO fine-tuning of the SFT model")
    r.add_argument("--init", default="sft.pt")
    r.add_argument("--out", default="rl.pt")
    r.add_argument("--steps", type=int, default=2000)
    r.add_argument("--group", type=int, default=8)
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--lr", type=float, default=2e-5)
    r.add_argument("--kl", type=float, default=0.05)
    r.add_argument("--unlabeled", type=Path, help="folder of mp3s for reward-only (unlabeled) RL")

    e = sub.add_parser("eval", help="event F1 / playability of a checkpoint on the val split")
    e.add_argument("ckpt", nargs="?", default="rl.pt")
    e.add_argument("--baseline", action="store_true", help="evaluate the heuristic ADTOF baseline instead")

    c = sub.add_parser("chart", help="mp3 -> Clone Hero song folder")
    c.add_argument("audio", type=Path)
    c.add_argument("--out", type=Path, default=Path("songs"))
    c.add_argument("--ckpt", default="rl.pt")
    c.add_argument("--baseline", action="store_true", help="use the heuristic pipeline, no learned model")
    c.add_argument("--no-post", action="store_true", help="skip the post-processing stages (ghost snares, hat/ride patterns, playability)")
    c.add_argument("--folder-name", help="output folder name (default '<artist> - <title>')")
    c.add_argument("--artist", help="override the artist")
    c.add_argument("--song-name", help="override the song title in notes.chart / song.ini")

    a = ap.parse_args(argv)

    if a.cmd == "manifest":
        from .enchor import crawl_manifest

        crawl_manifest(drums_reviewed=not a.all, delay=a.delay)
    elif a.cmd == "download":
        from .enchor import download_all

        download_all(limit=a.limit, delay=a.delay, one_per_song=not a.all_versions)
    elif a.cmd == "build":
        from .dataset import build

        i, n = map(int, a.shard.split("/"))
        build(limit=a.limit, shard=(i, n))
    elif a.cmd == "train":
        from .train_sft import train

        train(epochs=a.epochs, batch=a.batch, lr=a.lr, adtof_init=not a.no_adtof_init, out=a.out,
              resume=a.resume)
    elif a.cmd == "rl":
        from .rl import train_rl

        train_rl(init=a.init, out=a.out, steps=a.steps, group=a.group, batch=a.batch, lr=a.lr,
                 kl_coef=a.kl, unlabeled=a.unlabeled)
    elif a.cmd == "eval":
        from .evaluate import evaluate

        evaluate(None if a.baseline else a.ckpt)
    elif a.cmd == "chart":
        from .infer import chart_song

        print(chart_song(a.audio, a.out, ckpt=None if a.baseline else a.ckpt, post=not a.no_post,
                         folder_name=a.folder_name, artist=a.artist, song_name=a.song_name))


if __name__ == "__main__":
    main()
