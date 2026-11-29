ETALON 2 (2026-11-29, user: "фиксируем текущее состояние как эталон 2"): current live state of all three studio chains and env files.
Etalon 1 = pipewire/70-scarlett-input1-studio.conf.ETALON (Scarlett only, before the headset/laptop regeneration).
Differences to etalon 1: nsfilter pull_out fix + --rt 10 on all mics, headset chain regenerated from the Scarlett preset
(hb1 +12 dB @100, hb5 +6 dB @4k, hb6 highshelf +6 dB @3k, dens 40 %), laptop chain regenerated.
Restore: copy 70/71/72 into ~/.config/pipewire/pipewire.conf.d and env/*.env into ~/.config/nsport, restart pipewire, then gna-mic@scarlett/headset/laptop.
