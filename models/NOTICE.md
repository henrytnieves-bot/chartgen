# Model weights: attribution and license

`w4_widen.pt` is licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(full text in `models/LICENSE`). Non-commercial use only; adaptations must be shared under the same license.

It is an adaptation of the ADTOF Frame-RNN drum-transcription model by Mickaël Zehren, Marco Alunno and Paolo Bientinesi
(https://github.com/MZehren/ADTOF, CC BY-NC-SA 4.0), via the PyTorch port https://github.com/xavriley/ADTOF-pytorch:

- M. Zehren, M. Alunno, P. Bientinesi, "ADTOF: A large dataset of non-synthetic music for automatic drum transcription", ISMIR 2021, pp. 818–824.
- M. Zehren, M. Alunno, P. Bientinesi, "High-Quality and Reproducible Automatic Drum Transcription from Crowdsourced Data", Signals 4(4), 768–787, 2023. https://doi.org/10.3390/signals4040042

Changes made: the network was widened 4× by function-preserving widening of the ADTOF weights, the 5-class output was replaced
by an 8-class pro-drums head (kick, snare, yellow/blue/green tom, yellow/blue/green cymbal), and the model was trained for
150,000 steps on 7,063 community-charted Clone Hero songs. The training data is not distributed.

The original authors do not endorse this adaptation.

Copyright (c) 2026 henrytnieves-bot (adaptation).
