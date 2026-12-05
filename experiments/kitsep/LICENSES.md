# Downloads for experiments/kitsep (local, non-commercial research use; not redistributed)

| Item | URL | Licence |
|---|---|---|
| tinysoundfont 0.3.7 (pip, --no-deps) | https://pypi.org/project/tinysoundfont/ | MIT |
| GeneralUser GS v2.0.3 (DEV soundfont) -> /Volumes/maxone/chartgen/kitsep/sf/GeneralUser-GS.sf2 | https://github.com/mrbumpy409/GeneralUser-GS/raw/main/GeneralUser-GS.sf2 | GeneralUser GS licence (free for private/commercial use; inherits sample rights) |
| FluidR3_GM (TEST soundfont), extracted from Debian fluid-soundfont-gm 3.1-6 -> .../sf/FluidR3_GM.sf2 | https://deb.debian.org/debian/pool/main/f/fluid-soundfont/fluid-soundfont-gm_3.1-6_all.deb | MIT (per Debian copyright file) |
| htdemucs_ft drums model f7e0c4bc-ba3fe64a.th (84 MB) -> kitsep/dms/torch/hub/checkpoints | https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/f7e0c4bc-ba3fe64a.th | MIT (demucs) |
| TimGM6mb.sf2 (synthmask training soundfont; Debian timgm6mb-soundfont 1.3-5) -> .../sf/TimGM6mb.sf2 | https://deb.debian.org/debian/pool/main/t/timgm6mb-soundfont/timgm6mb-soundfont_1.3-5_all.deb | GPL-2 (used only to render local training audio; not redistributed) |
| LarsNet code (polimi-ispl/larsnet: larsnet.py, unet.py, config.yaml, separate.py) -> /Volumes/maxone/chartgen/kitsep/larsnet (git clone stalled; raw files fetched) | https://github.com/polimi-ispl/larsnet | repo licence file not retrievable (404 for LICENSE); weights CC BY-NC 4.0 |
| LarsNet pretrained_{kick,snare,toms,hihat,cymbals}_unet.pth (5 x 118 MB) -> .../kitsep/larsnet_weights | https://huggingface.co/JosefKuchar/LarsNet (HF mirror of official weights) | CC BY-NC 4.0 (HF card: cc-by-nc-4.0); trained on StemGMD (CC BY 4.0) |
| Demucs htdemucs_ft weights (bag of 4, auto-downloaded by demucs into ~/.cache/torch/hub/checkpoints) | https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/ | MIT |
| (no download) STAR Drums test split already on disk (instruments/star), used locally to build the real-Demucs training pool | n/a | see STAR_publication/LICENSE; not redistributed |
| drumsep6_gate: nothing newly downloaded. Used pre-existing /Volumes/maxone/chartgen/instruments/drumsep/dl/{drumsep.ckpt,config.yaml} (MDX23C DrumSep, aufr33/jarredou; no licence stated upstream, local research only) and MSST code (MIT) + purepy shims already on disk | n/a | n/a |
| (verification) MuseScore_General_Full.sf3 from Debian musescore-general-soundfont 0.2.1-1 (FRESH held-out soundfont) -> /Volumes/maxone/chartgen/kitsep/verify/msgen | https://deb.debian.org/debian/pool/main/m/musescore-general-soundfont/musescore-general-soundfont_0.2.1-1_all.deb | MIT (MuseScore General licence; local rendering only) |
