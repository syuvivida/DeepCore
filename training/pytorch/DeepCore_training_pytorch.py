#!/usr/bin/env python3
##############################################################################################
##  DeepCore TRAINING, PyTorch version, for the Phase-2 DeepCoreNtuplizer output
##  (120 x 45 window of 25 x 100 um pixels; the window size is read from the ntuple, so
##   Phase-1 30 x 30 ntuples also work)
##
##  Environment (lxplus-gpu, EL9), e.g.:
##      source /cvmfs/sft.cern.ch/lcg/views/LCG_xxx_cuda/x86_64-el9-gcc*-opt/setup.sh   # has torch + uproot
##   or a venv:  pip install torch uproot awkward pandas matplotlib onnx
##
##  Usage:
##   central input (recommended):
##     python DeepCore_training_pytorch.py --trainPath "/eos/.../training/*.root" \
##                                         --valPath   "/eos/.../validation/*.root" --epochs 20
##   local single file (last 20% used for validation):
##     python DeepCore_training_pytorch.py --input ntuple.root --epochs 5
##   continue a training:
##     python DeepCore_training_pytorch.py ... --continueTraining --weights DeepCore_ckpt_ep010.pt \
##                                         --csv loss_plots_0_10.csv --lr 1e-4 --loss ROIsoft
##   other network (Phase-2: the v22 net sees only 0.7 mm in x; dilated ~1.8 mm, unet ~2.5 mm):
##     python DeepCore_training_pytorch.py --trainPath ... --arch dilated            # --dilation 4 (default)
##     python DeepCore_training_pytorch.py --trainPath ... --arch unet               # --unetWidth 32 (default)
##     python DeepCore_training_pytorch.py --trainPath ... --arch dilated --dilation 8 --dilationY 2
##     python DeepCore_training_pytorch.py --trainPath ... --arch hybrid             # dilated (8) + unet trunks
##   jet eta / pT enter the network multiplied by --jetEtaScale (1) / --jetPtScale (1e-3) inside the model,
##   so the exported ONNX graph still takes the raw jet eta and pT [GeV] (old checkpoints keep scale 1).
##   two-layer DeepCore (ntuples with layer3Targets = True): targets on layers 2 and 3, 2 x 3 output slots
##     python DeepCore_training_pytorch.py --trainPath ... --targetLayers 2 --arch hybrid
##     start from a trained one-layer network (the layer-3 outputs start as copies of the layer-2 ones):
##     python DeepCore_training_pytorch.py --trainPath ... --targetLayers 2 --initWeights DeepCore_ckpt_ep050.pt
##   export for CMSSW (ONNX, same input/output layout as the TF graph):
##     python DeepCore_training_pytorch.py --weights DeepCore_ckpt_ep020.pt --exportONNX DeepCore_phase2.onnx
##
##  Training recipe of the Run-2 barrel network (for orientation, Phase-2 needs its own tuning):
##     LR 2e-4 -> 1e-4 -> 7e-5 with loss ROI, then ROIsoft with LR 7e-5 -> 1e-6 -> 1e-7
##
##  Prediction and validation plots: DeepCore_testing_pytorch.py
##############################################################################################
import os
import sys
import json
import math
import time
import argparse

_nthreads = str(min(8, os.cpu_count() or 1))
os.environ.setdefault("OMP_NUM_THREADS", _nthreads)
os.environ.setdefault("MKL_NUM_THREADS", _nthreads)

import numpy as np
import torch
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deepcore_common as dc

parser = argparse.ArgumentParser(description="DeepCore NN training (PyTorch)")
parser.add_argument("--input", dest="Input", default="", help="local input ROOT file (last valSplit used for validation)")
parser.add_argument("--trainPath", dest="TrainPath", default="", help='glob of training files, e.g. "/eos/.../training/*.root"')
parser.add_argument("--valPath", dest="ValPath", default="", help="glob of validation files")
parser.add_argument("--cycles", dest="Cycles", default="latest", choices=["all", "latest"],
                    help="TTree cycles to read in each file (default: only the highest cycle)")
parser.add_argument("--valSplit", type=float, default=0.2, help="validation fraction for --input")
parser.add_argument("--geometry", default="phase2", choices=["phase2", "phase1"], help="pixel geometry (plots only)")
parser.add_argument("--layNum", type=int, default=4, help="number of layers used from cluster_measured")
parser.add_argument("--arch", default=None, choices=list(dc.ARCHS),
                    help="network: v22 (DeepCore 2.2, default), dilated (dilation in x, same size), unet "
                         "(encoder-decoder), hybrid (dilated + unet trunks side by side); taken from the "
                         "checkpoint when continuing/exporting")
parser.add_argument("--dilation", type=int, default=None, help="x dilation of --arch dilated (default 4) or hybrid (default 8)")
parser.add_argument("--unetWidth", type=int, default=None, help="base number of channels of --arch unet/hybrid (default 32)")
parser.add_argument("--dilationY", type=int, default=None,
                    help="y dilation of --arch dilated/hybrid (default 1 = no dilation in y; 2 sees ~43 of 45 pixels)")
parser.add_argument("--jetPtScale", type=float, default=None,
                    help="jet pT [GeV] is multiplied by this inside the network (default %g for new trainings, "
                         "1 for old checkpoints)" % dc.DEFAULT_JET_PT_SCALE)
parser.add_argument("--jetEtaScale", type=float, default=None,
                    help="jet eta is multiplied by this inside the network (default %g)" % dc.DEFAULT_JET_ETA_SCALE)
parser.add_argument("--targetLayers", type=int, default=None, choices=[1, 2],
                    help="1: targets on layer 2 (default); 2: layers 2 and 3 (two-layer DeepCore, needs trackPar_L3 "
                         "in the ntuples); taken from the checkpoint when continuing/exporting")
parser.add_argument("--initWeights", default="",
                    help="start a new training from this checkpoint (architecture and normalization taken from it); "
                         "with --targetLayers 2 a one-layer checkpoint is allowed: its output layers are tiled")
parser.add_argument("--epochs", dest="Epochs", type=int, default=2, help="number of epochs to train")
parser.add_argument("--continueTraining", dest="continueTraining", action="store_true", help="continue from --weights")
parser.add_argument("--weights", dest="Weights", default="", help="checkpoint (.pt) to continue from / to export")
parser.add_argument("--epochsstart", dest="EpochsStart", type=int, default=-1,
                    help="first epoch number (default: taken from the checkpoint, 0 for a new training)")
parser.add_argument("--csv", dest="Csv", default="", help="csv of previous losses, to plot all epochs")
parser.add_argument("--batchSize", type=int, default=64)
parser.add_argument("--lr", type=float, default=2e-4, help="learning rate (Adam)")
parser.add_argument("--loss", default="ROI", choices=["ROI", "ROIsoft"],
                    help="probability loss: ROI (early training) or ROIsoft (late training)")
parser.add_argument("--posWeight", type=float, default=10.,
                    help="pos_weight of the probability cross entropy (10 in the TF code); the 120x45 window "
                         "has 6x more empty pixels than 30x30, so a larger value may be needed")
parser.add_argument("--norm", default="auto", choices=["auto", "phase1"],
                    help="standardization of the track parameters in the loss: computed from the training "
                         "sample (auto) or the Phase-1 constants")
parser.add_argument("--normEvents", type=int, default=300, help="events used to compute the normalization")
parser.add_argument("--stepsPerEpoch", type=int, default=0, help="limit the number of batches per epoch (0 = full pass)")
parser.add_argument("--valSteps", type=int, default=0, help="limit the number of validation batches (0 = full pass)")
parser.add_argument("--shuffleBuffer", type=int, default=2000, help="events in the shuffling buffer (0 = no shuffle)")
parser.add_argument("--workers", type=int, default=4, help="DataLoader workers")
parser.add_argument("--amp", action="store_true", help="mixed precision on GPU")
parser.add_argument("--cpu", action="store_true", help="force CPU")
parser.add_argument("--deb1ev", dest="deb1ev", action="store_true", help="debug: train on a single event")
parser.add_argument("--checkSample", dest="checkSample", action="store_true", help="check for NaN/inf in the inputs before training")
parser.add_argument("--extraValidation", dest="extraValidation", action="store_true",
                    help="chi2-based efficiency / fake rate on validation events after each epoch")
parser.add_argument("--extraValEvents", type=int, default=2000, help="events used by --extraValidation")
parser.add_argument("--probThr", type=float, default=0.85,
                    help="probability threshold for the --extraValidation plots (0.5, 0.7 and 0.95 are also printed)")
parser.add_argument("--printEvery", type=int, default=200,
                    help="print the running loss, speed and memory every N batches (0 = only at the end of the epoch)")
parser.add_argument("--loaderTimeout", type=int, default=900,
                    help="seconds a DataLoader worker may take to deliver one batch before the job stops with an "
                         "error (a hung read from EOS); 0 = wait forever")
parser.add_argument("--exportONNX", default="", help="write the model in --weights (or the trained one) to ONNX")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
print("device:", device, (torch.cuda.get_device_name(0) if device.type == "cuda" else ""))

# ------------------------------------------------------------------------------------------------
# inputs
# ------------------------------------------------------------------------------------------------
if args.Input:
    print("WARNING: using local data (also for training!)")
    all_src = dc.tree_sources(args.Input, args.Cycles)
    if not all_src:
        sys.exit("ERROR: no {}/{} in {}".format(dc.INPUT_MODULE, dc.INPUT_TREE, args.Input))
    train_src, val_src = dc.split_sources(all_src, args.valSplit)
elif args.TrainPath:
    train_src = dc.tree_sources(args.TrainPath, args.Cycles)
    val_src = dc.tree_sources(args.ValPath, args.Cycles) if args.ValPath else []
    if not train_src:
        sys.exit("ERROR: no training trees found with --trainPath " + args.TrainPath)
elif not args.exportONNX:
    sys.exit("ERROR: give --input FILE.root or --trainPath/--valPath")
else:
    train_src, val_src = [], []

if args.deb1ev and train_src:
    train_src = [dict(train_src[0], stop=train_src[0]["start"] + 1, n=1)]
    val_src = list(train_src)

ckpt = None
if args.Weights:
    ckpt = torch.load(args.Weights, map_location="cpu", weights_only=False)
    print("loaded checkpoint", args.Weights, "(epoch {})".format(ckpt.get("epoch", "?")))

if train_src:
    jetDimX, jetDimY, nLayFile = dc.window_shape(train_src)
elif ckpt is not None:
    jetDimX, jetDimY, nLayFile = ckpt["config"]["jetDimX"], ckpt["config"]["jetDimY"], ckpt["config"]["layNum"]
else:
    sys.exit("ERROR: nothing to do")
layNum = min(args.layNum, nLayFile)
print("window: {} x {} pixels, {} layers (file has {})".format(jetDimX, jetDimY, layNum, nLayFile))
if args.geometry == "phase2" and (jetDimX, jetDimY) == (30, 30):
    print("WARNING: 30x30 window with --geometry phase2: is this a Phase-1 ntuple? (only plots are affected)")

n_train, n_val = dc.n_entries(train_src), dc.n_entries(val_src)
print("training events =", n_train, ", validation events =", n_val)

# ------------------------------------------------------------------------------------------------
# model, normalization, optimizer
# ------------------------------------------------------------------------------------------------
init = None
if args.initWeights:
    if ckpt is not None:
        sys.exit("ERROR: give either --weights (continue/export) or --initWeights (new training), not both")
    init = torch.load(args.initWeights, map_location="cpu", weights_only=False)
    print("initial weights from", args.initWeights, "(epoch {})".format(init.get("epoch", "?")))

if ckpt is not None:   # the architecture and the jet scaling belong to the checkpoint
    ccfg = dict(ckpt.get("config", {}), layNum=layNum)
    model = dc.model_from_config(ccfg).to(device)
    for opt, key, val in [("--arch", "arch", args.arch), ("--dilation", "dilation", args.dilation),
                          ("--unetWidth", "width", args.unetWidth), ("--dilationY", "dilationY", args.dilationY),
                          ("--jetPtScale", "jetPtScale", args.jetPtScale),
                          ("--jetEtaScale", "jetEtaScale", args.jetEtaScale)]:
        if val is not None and val != model.config().get(key, val):
            print("WARNING: %s %s ignored, the checkpoint has %s = %s" % (opt, val, key, model.config().get(key)))
    if args.targetLayers is not None and args.targetLayers != model.target_layers:
        print("WARNING: --targetLayers %d ignored, the checkpoint has %d" % (args.targetLayers, model.target_layers))
    model.load_state_dict(ckpt["model"])
elif init is not None:   # new training from another checkpoint: its architecture, possibly more target layers
    model = dc.model_from_config(dict(init.get("config", {}), layNum=layNum,
                                      targetLayers=args.targetLayers or init.get("config", {}).get("targetLayers", 1))).to(device)
    tiled = dc.load_state_tiled(model, init["model"])
    if tiled:
        print("output layers tiled for the extra target layer:", ", ".join(tiled))
else:
    model = dc.build_model(arch=args.arch or "v22", lay_num=layNum,
                           jet_eta_scale=dc.DEFAULT_JET_ETA_SCALE if args.jetEtaScale is None else args.jetEtaScale,
                           jet_pt_scale=dc.DEFAULT_JET_PT_SCALE if args.jetPtScale is None else args.jetPtScale,
                           dilation=args.dilation, width=args.unetWidth or 32,
                           dilation_y=args.dilationY or 1, target_layers=args.targetLayers or 1).to(device)
print(model)
print("architecture:", model.config())
print("trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
rfx, rfy = dc.receptive_field(model, jetDimX, jetDimY)
print("receptive field of a central output pixel: {} x {} pixels (window {} x {})".format(rfx, rfy, jetDimX, jetDimY))

targetLayers = model.target_layers
print("target layers:", "2 and 3" if targetLayers == 2 else "2")
if targetLayers == 2:
    dc.require_l3(train_src + val_src)
if ckpt is not None and "norm" in ckpt:
    norm = ckpt["norm"]
elif init is not None and "norm" in init:
    norm = init["norm"]
elif args.norm == "phase1" or not train_src:
    norm = dict(dc.PHASE1_NORM)
else:
    print("computing the track-parameter normalization on {} events ...".format(args.normEvents))
    norm = dc.compute_norm(train_src, layNum, args.normEvents)
print("normalization: mean =", np.round(norm["mean"], 4), " sd =", np.round(norm["sd"], 4))
mean_t, inv_sd_t = dc.norm_tensors(norm, device)

config = dict(jetDimX=jetDimX, jetDimY=jetDimY, layNum=layNum, overlapNum=dc.OVERLAP_NUM, parNum=dc.PAR_NUM,
              geometry=args.geometry, **model.config())


def export_onnx(path):
    import torch.onnx
    exp = dc.DeepCoreExport(model).to("cpu").eval()
    model.to("cpu")
    dummy = (torch.zeros(1, 1), torch.full((1, 1), 500.), torch.zeros(1, jetDimX, jetDimY, layNum))
    kw = dict(input_names=["input_1", "input_2", "input_3"], output_names=["output_node0", "output_node1"],
              dynamic_axes={n: {0: "batch"} for n in ["input_1", "input_2", "input_3", "output_node0", "output_node1"]},
              opset_version=17)
    try:  # classic TorchScript exporter (newer torch defaults to dynamo, which needs onnxscript)
        torch.onnx.export(exp, dummy, path, dynamo=False, **kw)
    except TypeError:  # older torch without the dynamo argument
        torch.onnx.export(exp, dummy, path, **kw)
    with open(os.path.splitext(path)[0] + "_config.json", "w") as f:
        json.dump(dict(config, norm=norm), f, indent=1)
    print("ONNX model written to", path)
    model.to(device)


if args.exportONNX and not train_src:
    export_onnx(args.exportONNX)
    sys.exit(0)

if args.continueTraining and ckpt is None:
    sys.exit("ERROR: --continueTraining needs --weights CHECKPOINT.pt")
if args.EpochsStart >= 0:
    start_epoch = args.EpochsStart
elif args.continueTraining:
    start_epoch = int(ckpt.get("epoch", 0))
else:
    start_epoch = 0
epochs = args.Epochs

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
if args.continueTraining and ckpt is not None and "optimizer" in ckpt:
    try:
        optimizer.load_state_dict(ckpt["optimizer"])
        for g in optimizer.param_groups:  # the learning rate on the command line wins
            g["lr"] = args.lr
    except ValueError as e:
        print("WARNING: optimizer state not restored:", e)
scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))
soft = (args.loss == "ROIsoft")
print("loss: par = mse_select_clipped, prob = {}_crossentropy (pos_weight={}), lr = {}".format(args.loss, args.posWeight, args.lr))

# ------------------------------------------------------------------------------------------------
# data loaders
# ------------------------------------------------------------------------------------------------
def make_loader(sources, shuffle):
    ds = dc.DeepCoreDataset(sources, layNum, with_target=True, shuffle_buffer=(args.shuffleBuffer if shuffle else 0),
                            target_layers=targetLayers)
    nw = min(args.workers, len(sources))
    # "fork" workers on Linux (Python >= 3.14 defaults to "forkserver", which re-runs this script)
    ctx = "fork" if (nw > 0 and sys.platform.startswith("linux")) else None
    return ds, torch.utils.data.DataLoader(ds, batch_size=args.batchSize, num_workers=nw,
                                           pin_memory=(device.type == "cuda"), persistent_workers=False,
                                           multiprocessing_context=ctx, worker_init_fn=dc.worker_init,
                                           timeout=(args.loaderTimeout if nw > 0 else 0))


if args.checkSample:
    print("checksample")
    for s in train_src + val_src:
        for c in dc.read_chunks(s, dc.BRANCHES_IN + dc.target_branches(targetLayers), 256, layNum):
            for b, v in c.items():
                if not np.all(np.isfinite(v)):
                    print("file", s["file"], s["tree"], b, ": NaN/inf found")
    print("checksample: done")

train_ds, train_loader = make_loader(train_src, shuffle=not args.deb1ev)
val_ds, val_loader = make_loader(val_src, shuffle=False) if val_src else (None, None)


def run_epoch(loader, train, max_steps):
    model.train(train)
    tot = np.zeros(3)
    nb = 0
    t0 = tlast = time.time()
    tag = "train" if train else "val"
    if args.printEvery:
        print("  [%s] waiting for the first batch (filling the shuffle buffer: %d events per worker) ..."
              % (tag, args.shuffleBuffer if train else 0), flush=True)
    with torch.set_grad_enabled(train):
        for i, batch in enumerate(loader):
            if i == 0 and args.printEvery:
                print("  [%s] first batch after %.0f s" % (tag, time.time() - t0), flush=True)
            if max_steps and i >= max_steps:
                break
            clus, eta, pt, tpar, tprob, wei = dc.to_device(batch, device)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                par, logit = model(clus, eta, pt)
            par, logit = par.float(), logit.float()
            lp = dc.loss_par(par, tpar, mean_t, inv_sd_t)
            lc = dc.loss_prob(logit, tprob, wei, soft=soft, pos_weight=args.posWeight)
            loss = lp + lc  # loss_weights = [1, 1]
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            tot += [loss.item(), lp.item(), lc.item()]
            nb += 1
            if args.printEvery and nb % args.printEvery == 0:
                now = time.time()
                mem = ("  GPU mem %.1f GB" % (torch.cuda.max_memory_allocated() / 1e9)) if device.type == "cuda" else ""
                print("  [%s] batch %d  loss %.5f (par %.5f, prob %.5f)  %.0f events/s  elapsed %.0f s%s" % (
                    tag, nb, tot[0] / nb, tot[1] / nb, tot[2] / nb, args.printEvery * args.batchSize / (now - tlast),
                    now - t0, mem), flush=True)
                tlast = now
    return tot / max(nb, 1), nb


EXTRA_THR = sorted({0.5, 0.7, 0.95, args.probThr})


LAYER_TAGS = ["", "_L3"][:targetLayers]   # suffix of the rates of each target layer


def extra_validation():
    """efficiency / fake rate on the first --extraValEvents validation events, {threshold: rates}; with two target
    layers each layer is evaluated on its own slots, the layer-3 rates carry the suffix _L3."""
    model.eval()
    ov = dc.OVERLAP_NUM
    tot, seen = {(t, l): {} for t in EXTRA_THR for l in range(targetLayers)}, 0
    with torch.no_grad():
        for batch in (train_loader if val_loader is None else val_loader):
            clus, eta, pt, tpar, tprob, _ = dc.to_device(batch, device)
            par, logit = model(clus, eta, pt)
            par, prob = par.float().cpu().numpy(), torch.sigmoid(logit[..., 0].float()).cpu().numpy()
            tpar, tprob = tpar.cpu().numpy(), tprob[..., 0].cpu().numpy()
            for t in EXTRA_THR:
                for l in range(targetLayers):
                    sl = slice(l * ov, (l + 1) * ov)
                    for k, v in dc.eff_fake_counts(par[..., sl, :], prob[..., sl], tpar[..., sl, :], tprob[..., sl], t).items():
                        tot[(t, l)][k] = tot[(t, l)].get(k, 0) + v
            seen += len(par)
            if seen >= args.extraValEvents:
                break
    res = {t: {} for t in EXTRA_THR}
    for (t, l), n in tot.items():
        res[t].update({k + LAYER_TAGS[l]: v for k, v in dc.eff_fake_rates(n).items()})
    return res


# ------------------------------------------------------------------------------------------------
# training
# ------------------------------------------------------------------------------------------------
history = {k: [] for k in ["epoch", "loss", "val_loss", "par_loss", "val_par_loss", "prob_loss", "val_prob_loss"]}
extra = {k + tag: [] for tag in LAYER_TAGS for k in ["eff_4", "fake_4", "eff_8", "fake_8", "empty"]}
print("training: start, epochs {} -> {}".format(start_epoch, start_epoch + epochs))
for ep in range(start_epoch, start_epoch + epochs):
    t0 = time.time()
    train_ds.set_epoch(ep)
    tr, nb = run_epoch(train_loader, True, args.stepsPerEpoch)
    if val_loader is not None:
        va, nvb = run_epoch(val_loader, False, args.valSteps)
    else:
        va, nvb = np.full(3, np.nan), 0
    for k, v in zip(history, [ep + 1, tr[0], va[0], tr[1], va[1], tr[2], va[2]]):
        history[k].append(v)
    print("epoch {:4d}  {:5.0f}s  loss {:.5f} (par {:.5f}, prob {:.5f})  val_loss {:.5f} (par {:.5f}, prob {:.5f})  [{} / {} batches]"
          .format(ep + 1, time.time() - t0, tr[0], tr[1], tr[2], va[0], va[1], va[2], nb, nvb))
    if args.extraValidation:
        r = extra_validation()
        for k in extra:
            extra[k].append(r[args.probThr][k])
        for t in EXTRA_THR:
            print("   prob > %.2f: " % t, {k: round(v, 4) for k, v in r[t].items()}, flush=True)
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=ep + 1, norm=norm,
                    config=config, val_loss=float(va[0])),
               "DeepCore_ckpt_ep{:03d}.pt".format(ep + 1))

final_name = "DeepCore_train_ev{ev}_ep{ep}.pt".format(ev=n_train, ep=start_epoch + epochs)
torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=start_epoch + epochs,
                norm=norm, config=config), final_name)
print("training: completed, model saved in", final_name)

# ------------------------------------------------------------------------------------------------
# loss plots (csv keeps the same columns as the TF version)
# ------------------------------------------------------------------------------------------------
arr = np.array([history[k] for k in history]).T
np.savetxt("loss_plots_{}_{}.csv".format(start_epoch, start_epoch + epochs), arr, delimiter=",")
if args.continueTraining and args.Csv:
    arr_full = np.vstack((np.loadtxt(args.Csv, delimiter=",", ndmin=2), arr))
    np.savetxt("loss_plots_full_0_{}.csv".format(start_epoch + epochs), arr_full, delimiter=",")
else:
    arr_full = arr

with PdfPages("loss_file_ep{}_ev{}.pdf".format(start_epoch + epochs, n_train)) as pdf_loss:
    for cols, title in [((1, 2), "Model Loss"), ((3, 4), "TP Loss"), ((5, 6), "TCP Loss")]:
        plt.figure()
        plt.yscale("log")
        plt.plot(arr_full[:, 0], arr_full[:, cols[0]], marker="o")
        plt.plot(arr_full[:, 0], arr_full[:, cols[1]], marker="o")
        plt.title(title)
        plt.ylabel("Loss")
        plt.xlabel("Epoch")
        plt.grid(True)
        plt.legend(["train", "validation"], loc="upper right")
        pdf_loss.savefig(bbox_inches="tight")
        plt.close()
    if args.extraValidation:
        for keys, title in [(("eff_4", "eff_8"), "Efficiency of track finding"), (("fake_4", "fake_8", "empty"), "Fake Rate")]:
          for tag in LAYER_TAGS:
            plt.figure()
            for k in keys:
                plt.plot(history["epoch"], extra[k + tag], marker="o")
            plt.title(title + (" (layer 3)" if tag else (" (layer 2)" if targetLayers == 2 else "")))
            plt.xlabel("Epoch")
            plt.grid(True)
            plt.ylim(0, 1.02)
            plt.ylabel("prob > %.2f" % args.probThr)
            plt.legend(["chi2 < 4", "chi2 < 8", "far from any true track"][:len(keys)])
            pdf_loss.savefig(bbox_inches="tight")
            plt.close()
print("loss plots written")

if args.exportONNX:
    try:
        export_onnx(args.exportONNX)
    except Exception as e:
        print("WARNING: ONNX export failed ({}); the checkpoint {} is saved, export later with "
              "--weights {} --exportONNX FILE.onnx".format(e, final_name, final_name))
