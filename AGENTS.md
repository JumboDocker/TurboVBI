# TurboVBI

MATLAB research code implementing the Turbo-VBI algorithm for robust recovery of
structured sparse signals with an uncertain sensing matrix (compressive sensing).
There are no services, servers, or databases — only MATLAB `.m` scripts run in an
interpreter.

## Cursor Cloud specific instructions

This repo has no MATLAB license available, so the code is run with **GNU Octave**
(MATLAB-compatible). Octave and its `statistics`, `signal`, and `communications`
packages are pre-installed in the environment.

Non-obvious caveats:

- **Helper functions and data live in `Turbo-VBI.zip`.** The main driver depends on
  functions (`senMat_Gen`, `Simple_MP_part_withoutV_Markov`, `MC_BG_Gen_SU`, ...) and
  data files (`x.mat`, `x2.mat`) that are NOT in the working tree — they are inside
  `Turbo-VBI.zip`. The update script extracts it to `Turbo-VBI/` (untracked). Add that
  folder to the Octave path before running anything: `addpath('Turbo-VBI')`.
- **`dftmtx` requires the communications package.** Run `pkg load communications`
  before executing the driver, or you get `'dftmtx' undefined`.
- **Headless plotting.** There is no display. Set `XDG_RUNTIME_DIR=/tmp/runtime-ubuntu`,
  use `graphics_toolkit('gnuplot')` and `set(0,'defaultfigurevisible','off')`, then
  save figures with `print(gcf,'-dpng', '<path>')`.

Run the main experiment (produces an NMSE-vs-SNR plot; ~15s):

```bash
export XDG_RUNTIME_DIR=/tmp/runtime-ubuntu
octave --no-gui -q --eval "pkg load communications; graphics_toolkit('gnuplot'); set(0,'defaultfigurevisible','off'); addpath('.'); addpath('Turbo-VBI'); source('VBI12_20test_Reweight_L1.m'); print(gcf,'-dpng','/tmp/nmse.png');"
```

The `success-edition/*.m` scripts are alternate self-contained algorithm variants and
can be run the same way (most generate their own synthetic data, so they may not need
`Turbo-VBI/` on the path).

Lint / syntax check (no build step exists — scripts are interpreted):

```bash
octave --no-gui -q --eval "__parse_file__('VBI12_20test_Reweight_L1.m');"
```
