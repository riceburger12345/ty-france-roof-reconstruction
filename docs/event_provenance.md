# Event identification and limits

The official MLB replay listing and Game 1 coverage identify Padres at Brewers on **October 3, 2026**, **NLDS Game 1**, at **American Family Field**. The saved study concerns France’s ninth-inning roof-contact flyout. This public edition adds bibliographic event identification; it does not use coverage as an additional likelihood or change a launch parameter.

| Evidence | Identifier / source | Verification scope |
|---|---|---|
| MLB short replay | https://www.mlb.com/video/ty-france-flies-out-after-ball-hits-roof | Dated game listing and roof-contact title |
| MLB reviewed play | https://www.mlb.com/video/trevor-megill-in-play-out-s-to-ty-france | Corresponding reviewed-play listing; the public package does not redistribute this video |
| MLB Game 1 account | https://www.mlb.com/brewers/news/brewers-win-nlds-game-1-2026?t=nlds-a-coverage | Series game and park; article date is October 4 |
| MLB play account | https://www.mlb.com/amp/news/ty-france-s-fly-ball-hits-roof-cable-in-milwaukee-in-9th-inning.html | Description of the roof-contact catch |
| Saved project target key | `game_pk = 849830`, `at_bat_number = 76` in `analysis/camera/run_camera_uncertainty.py` | Used to exclude the target from the empirical prior. Not independently revalidated against the official event feed during packaging |
| Original analyzed video | SHA-256 `b97ba6912471482807304bfe6aafb5b65becacf49a989345f23d70f3e0ce7715`; 1,734 decoded frames | Exact private input identity; the listed web clips are not claimed byte-identical |
| Preserved impact bracket | Frames 1245–1246, zero-based decoded frame index | Native 1920×1080 source, not a transferable timestamp for a different encoding |

Pitch sequence, exact broadcast encoding provenance and official feed-key correspondence are not newly verified here. Acquisition of a differently edited replay does not reproduce the original frame numbers. No target recorded distance is used as an input or a public factual claim about the counterfactual.
