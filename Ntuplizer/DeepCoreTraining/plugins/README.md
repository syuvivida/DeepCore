# Two-layer DeepCore: hitless seeds on layer 2 and layer 3

The network gets a second set of outputs: the same 6 parameters (dx, dy, deta, dphi, pT, flag) and probability, defined
on the layer-3 module, in the pixel frame of image layer 3. In CMSSW every prediction above threshold gives a hitless
seed on the module of its own layer. A track can get a seed on layer 2, on layer 3, or both. No real hits are attached.

The two layers are predicted independently: the network does not pair a layer-2 prediction with a layer-3 one.

## Files

| File | Change | Goes to |
|---|---|---|
| `DeepCoreNtuplizerPhase2.cc` | `layer3Targets = True` also writes `trackPar_L3`, `trackProb_L3` | `Ntuplizer/DeepCoreTraining/plugins/` |
| `phase2_DeepCoreNtuplizer_twolayer.py` | the ntuplizer config with `layer3Targets = True` | `Ntuplizer/DeepCoreTraining/test/` |
| `deepcore_common.py`, `DeepCore_training_pytorch.py` | `--targetLayers 2`, `--initWeights` | `training/pytorch/` |
| `DeepCore_testing_pytorch.py`, `compare_testing.py` | `--targetLayer 3` evaluates the layer-3 outputs | same places as before |
| `DeepCoreSeedGeneratorPhase2.cc` | `seedLayers = [2, 3]`, `probThrL3` | `DeepCoreSeedGeneratorPhase2/plugins/` |
| `patches/*.patch` | the same changes as diffs. `seedgenerator_greedy.patch`: greedy windows only, against `../DeepCoreSeedGeneratorPhase2.cc` before the change. The `*_layer3_greedy` patches: both changes, against `orig/` | |
| `phase2_DeepCoreNtuplizer_greedy.py` | the ntuplizer config with `windowSelection = "greedy"` | `Ntuplizer/DeepCoreTraining/test/` |
| `orig/` | the files before the change | |

`../make_configs.sh` has the new `replace_2lay_*` configs, made only when `MODEL2=<two-layer model>.onnx` is given.

Everything is backward compatible. One-layer models, checkpoints and ntuples work as before. The producer reads the
number of output layers from the ONNX output size, and `seedLayers` defaults to `[2]`.

## Steps

1. Ntuples: run the ntuplizer with `layer3Targets = cms.bool(True)` (or `phase2_DeepCoreNtuplizer_twolayer.py`).
2. Training, starting from the current one-layer model. The trunk is kept, and the layer-3 outputs start as copies of
   the layer-2 ones:

   ```
   python DeepCore_training_pytorch.py --trainPath ".../training/*.root" --valPath ".../validation/*.root" \
       --targetLayers 2 --initWeights DeepCore_ckpt_ep050.pt --epochs 20 --extraValidation
   ```

   or from scratch: `--targetLayers 2 --arch hybrid ...`. With `--extraValidation`, the efficiency and fake rate are
   printed for each layer, with the suffix `_L3` for layer 3.
3. Check each layer:

   ```
   python DeepCore_testing_pytorch.py --input ... --predict --weights CKPT.pt --targetLayer 2
   python DeepCore_testing_pytorch.py --input ... --predict --weights CKPT.pt --targetLayer 3   # *_L3.npz
   python compare_testing.py DeepCore_prediction_evN_L3.npz:L3 --input ... --targetLayer 3 --l2Radius 1
   ```

4. Export: `python DeepCore_training_pytorch.py --weights CKPT.pt --exportONNX DeepCore_phase2_2lay.onnx`
5. CMSSW configs:

   ```
   MODEL2=DeepCore_phase2_2lay.onnx bash make_configs.sh 8 base_rebuild replace_dc22b050_q0_qerr05_pos \
       replace_2lay_dc22b050_q0_qerr05_pos replace_2lay_dc22b050_q0_qerr05_pos_l2 replace_2lay_dc22b050_q0_qerr05_pos_l3
   ```

## Choices to know about

- **Layer-3 module:** the most centrally crossed layer-3 module with clusters. The ntuplizer and the producer use the
  same rule, so the targets and the seeds are on the same module. Modules that are not 25 x 100 um are skipped.
- **Thresholds:** the layer-3 slots use the same offsets as layer 2 (`probThrDeltaOverlap`, `probThrDeltaL2off`,
  `probThrDeltaL134off`), with "layer 3 empty" in place of "layer 2 empty" and "layers 1, 2, 4 empty" in place of
  "layers 1, 3, 4 empty". `compare_testing.py --targetLayer 3` uses the same rule. `probThrL3` sets a separate base
  threshold.
- **deta, dphi and pT:** relative to the window direction, as for layer 2. They are the same quantities on both
  layers. Only the position is defined on the layer-3 module.
- **Loss:** both layers have equal weight. The parameter normalization is computed from the layer-2 targets.
- **Duplicates:** the layer-2 and layer-3 seeds of one track are far apart, so the event-wide duplicate removal keeps
  both. The duplicate trajectories are left to the trajectory cleaner, as for the pixel-pair seeds.
- **Window dump** (`dumpDir`, for `compare_images.py`): layer-2 slots only.

## What was tested

Tested on synthetic ntuples (24 windows, 120 x 45 x 4):
- one-layer training, then two-layer training from that checkpoint (output layers tiled)
- continuing a two-layer training
- prediction and `compare_testing.py` for each layer
- ONNX export of a one-layer and a two-layer model: onnxruntime matches torch to 1e-7, and the output-size test and
  the layer-3 slot indexing used in the producer give the right values
- `make_configs.sh` dry run: the `2lay` configs differ from the existing ones only in `seedLayers`, `weightFile` and
  the window settings

**Not compiled:** `DeepCoreNtuplizerPhase2.cc` and `DeepCoreSeedGeneratorPhase2.cc`. There is no CMSSW here, so run
`scram b` first.

# Greedy any-cluster windows (`windowSelection = "greedy"`)

This is in both producers (`../DeepCoreSeedGeneratorPhase2.cc` and the two-layer one here) and in the ntuplizer here,
with the same rule in all of them:

1. Windows on the merged clusters and on the jet direction, as before.
2. Then every other cluster of the same layer within `deltaR`, highest charge first. A cluster opens a window only if
   its crossing with r = `greedyRadius` (6.1 cm, layer 2) is not within `greedyCoverX` (0.09 cm) in r·Δφ and
   `greedyCoverY` (0.135 cm) in Δz of an existing window direction. Those are 60% of the half window (1.5 × 2.25 mm).
3. At most `greedyMaxWindows` (30) windows per jet. Merged and jet windows are always kept.

The default `windowSelection = "merged"` is the old behaviour, so the greedy windows are a superset of the merged ones.

Configs: `replace_dc22b050_q0_qerr05_pos_greedy` and `..._pos_greedy_dr025_pt100` in `../make_configs.sh`.
Ntuples for the check or a retraining: `phase2_DeepCoreNtuplizer_greedy.py`.

Toy test of the greedy block, compiled from the producer source: clusters spread uniformly within deltaR, plus the
jet window.

| deltaR | clusters per jet | windows per jet | clusters inside a window |
|---|---|---|---|
| 0.1 | 20 | 15 | 100% |
| 0.1 | 60 | 28 | 100% |
| 0.1 | 150 | 30 (cap) | 100% |
| 0.25 | 60 | 30 (cap) | 74% |
| 0.25 | 150 | 30 (cap) | 55% |

With deltaR 0.25, 30 windows are not enough. Raise `greedyMaxWindows`, or keep deltaR 0.1 for the greedy windows.
Larger `greedyCoverX/Y` (e.g. 0.13 / 0.2 cm, 90% of the half window) need roughly half as many windows, but more
tracks then sit near a window edge.
