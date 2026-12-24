"""
Common code for the PyTorch DeepCore training and testing scripts.

  * window geometry (Phase-2 by default; dimensions are read from the ntuple itself)
  * networks (fully convolutional: work for 120x45 and 30x30 windows), selected with --arch:
      v22     DeepCore 2.2 (the Keras layers)
      dilated v22 with dilation (4, 1) in x: sees ~1.8 mm in x on the 25 um Phase-2 pixels (v22: 0.7 mm)
      unet    encoder-decoder (x downsampled by 2 and 4, skip connections): sees the whole window
      hybrid  dilated trunk (full x resolution, best phi) and unet trunk (whole y, best eta) side by side,
              their features concatenated before the same output heads
    --dilationY > 1 also dilates the dilated / hybrid trunk in y (e.g. 2: ~43 of the 45 Phase-2 pixels)
    all with the jet eta / pT scaling inside the network (ONNX inputs unchanged: raw eta and pT [GeV])
  * losses (same maths as the TensorFlow version)
  * uproot-5 readers: streaming IterableDataset (multi-file, multi-cycle) and in-memory loader

Data layout (as written by DeepCoreNtuplizer, Phase-2 version):
  cluster_measured [N][X][Y][Nlayer]           X = 120, Y = 45 for Phase-2 (30x30 for Phase-1)
  trackPar         [N][X][Y][Nover][Npar+1]    (dx, dy, deta, dphi, pt, zero_flag); the flag is the loss weight
  trackProb        [N][X][Y][Nover]
  jet_eta, jet_pt  [N]
The network keeps the same channels-last layout at its outputs:
  par  [N][X][Y][Nover][Npar+1],  prob [N][X][Y][Nover][2]   (only [...,0] of prob is used)

Two-layer DeepCore (--targetLayers 2, ntuples made with layer3Targets = True):
  trackPar_L3 / trackProb_L3   the same targets on the layer-3 module, in the pixel frame of image layer 3
  The outputs have 2 x Nover slots: slots 0..Nover-1 = layer 2 (as before), Nover..2Nover-1 = layer 3, i.e.
  par [N][X][Y][2*Nover][Npar+1], prob [N][X][Y][2*Nover][2]; the targets are concatenated the same way, so the
  losses are unchanged. DeepCoreSeedGeneratorPhase2 reads the number of layers from the output size.
"""
import glob
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import uproot

INPUT_MODULE = "DeepCoreNtuplizerTest"
INPUT_TREE = "DeepCoreNtuplizerTree"
BRANCHES_IN = ["cluster_measured", "jet_eta", "jet_pt"]
BRANCHES_TGT = ["trackPar", "trackProb"]
BRANCHES_TGT_L3 = ["trackPar_L3", "trackProb_L3"]


def target_branches(target_layers=1):
    return BRANCHES_TGT + (BRANCHES_TGT_L3 if target_layers == 2 else [])

OVERLAP_NUM = 3
PAR_NUM = 5

# pixel pitch (cm) and approximate barrel-layer radii (cm, plotting only)
GEOMETRY = {
    "phase2": dict(pitchX=0.0025, pitchY=0.010, layerR=[3.0, 6.1, 10.4, 14.6]),   # TBPX, 25x100 um
    "phase1": dict(pitchX=0.0100, pitchY=0.015, layerR=[3.0, 6.8, 10.2, 16.0]),   # BPix, 100x150 um
}

# Phase-1 standardization of the track parameters used in the TF loss (kept as a fallback)
PHASE1_NORM = dict(mean=[0., 0., 0., 0., 95.], sd=[0.404, 0.478, 1.9, 2., 150.])


# ------------------------------------------------------------------------------------------------
# network
# ------------------------------------------------------------------------------------------------
ARCHS = ("v22", "dilated", "unet", "hybrid")

# Jet inputs enter the network as constant images next to the cluster-charge images (charges are ~1 after
# chargeNorm). New trainings scale them to O(1) inside the network; the ONNX inputs stay the raw jet eta
# and pT [GeV] that DeepCoreSeedGenerator(Phase2) feeds, so CMSSW needs no change. Checkpoints written
# before this option have no scale in their config and keep 1.0 (their original behaviour).
DEFAULT_JET_ETA_SCALE = 1.0
DEFAULT_JET_PT_SCALE = 1e-3


def _conv(cin, cout, k, dil=(1, 1), stride=(1, 1)):
    """'same' padding for odd kernels (any dilation); with stride the size is ceil(n / stride)."""
    k = (k, k) if isinstance(k, int) else tuple(k)
    pad = (dil[0] * (k[0] // 2), dil[1] * (k[1] // 2))
    return nn.Conv2d(cin, cout, k, stride=stride, padding=pad, dilation=dil)


def _heads(cin, overlap_num, par_num, target_layers=1):
    overlap_num = overlap_num * target_layers   # layer-3 slots follow the layer-2 slots
    par_head = nn.Sequential(
        _conv(cin, 18, 3), nn.ReLU(),
        _conv(18, 18, 3), nn.ReLU(),
        _conv(18, 18, 3), nn.ReLU(),
        _conv(18, overlap_num * (par_num + 1), 3),
    )
    prob_head = nn.Sequential(
        _conv(cin, 30, 3), nn.ReLU(),
        _conv(30, 30, 3), nn.ReLU(),
        _conv(30, 30, 3), nn.ReLU(),
        _conv(30, overlap_num * 2, 3),  # logits; sigmoid applied in the loss / at inference
    )
    return par_head, prob_head


class DeepCoreNet(nn.Module):
    """DeepCore 2.2 architecture (same layers as the Keras model), channels-first internally.
    Its receptive field is 29 x 29 pixels: the whole 30 x 30 Phase-1 window, but only 0.7 mm (29 x 25 um)
    of the 3 mm Phase-2 window in x. Subclasses replace the trunk to see further in x."""
    arch = "v22"

    def __init__(self, lay_num=4, overlap_num=OVERLAP_NUM, par_num=PAR_NUM,
                 jet_eta_scale=1.0, jet_pt_scale=1.0, target_layers=1, **kw):
        super().__init__()
        if target_layers not in (1, 2):
            raise ValueError("target_layers must be 1 (layer 2) or 2 (layers 2 and 3)")
        self.lay_num, self.overlap_num, self.par_num = lay_num, overlap_num, par_num
        self.target_layers = int(target_layers)
        self.jet_eta_scale, self.jet_pt_scale = float(jet_eta_scale), float(jet_pt_scale)
        self.trunk = self._make_trunk(lay_num + 2, **kw)
        self.par_head, self.prob_head = _heads(self.trunk_out, overlap_num, par_num, self.target_layers)

    def _make_trunk(self, cin):
        self.trunk_out = 30
        return nn.Sequential(
            _conv(cin, 50, 7), nn.ReLU(),
            _conv(50, 40, 5), nn.ReLU(),
            _conv(40, 40, 5), nn.ReLU(),
            _conv(40, 30, 5), nn.ReLU(),
            _conv(30, 30, 3), nn.ReLU(),
        )

    def features(self, x):
        return self.trunk(x)

    def forward(self, clusters, jet_eta, jet_pt):
        """clusters [N, L, X, Y]; jet_eta, jet_pt [N] (raw: eta, GeV).
        Returns par [N, X, Y, ov, par+1] and prob *logits* [N, X, Y, ov, 2] (Keras Reshape ordering);
        ov = target_layers x overlap_num (layer-2 slots first)."""
        n, _, nx, ny = clusters.shape
        jet = torch.stack([jet_eta * self.jet_eta_scale, jet_pt * self.jet_pt_scale], dim=1)
        jet = jet[:, :, None, None].expand(n, 2, nx, ny)  # = UpSampling2D
        h = self.features(torch.cat([clusters, jet], dim=1))
        ov = self.overlap_num * self.target_layers
        par = self.par_head(h).permute(0, 2, 3, 1).reshape(n, nx, ny, ov, self.par_num + 1)
        logit = self.prob_head(h).permute(0, 2, 3, 1).reshape(n, nx, ny, ov, 2)
        return par, logit

    def config(self):
        cfg = dict(arch=self.arch, jetEtaScale=self.jet_eta_scale, jetPtScale=self.jet_pt_scale)
        if self.target_layers != 1:           # one-layer checkpoints keep their config unchanged
            cfg["targetLayers"] = self.target_layers
        return cfg


class DeepCoreNetDilated(DeepCoreNet):
    """v22 layers with dilation (dil, dilY) in trunk layers 2-5: same parameters, but the convolutions sample
    every dil-th pixel in x (the 25 um direction), i.e. about the same physical distance as the Phase-1
    network with 100 um pixels. Receptive field in x for dil = 4: 71 pixels (1.8 mm), in y: 29 pixels
    (dilY = 1, the default and the behaviour of older checkpoints); dilY = 2 extends y to ~43 pixels."""
    arch = "dilated"

    def _make_trunk(self, cin, dilation=4, dilation_y=1):
        self.dilation, self.dilation_y = int(dilation), int(dilation_y)
        self.trunk_out = 30
        return _dilated_trunk(cin, (self.dilation, self.dilation_y))

    def config(self):
        cfg = dict(super().config(), dilation=self.dilation)
        if self.dilation_y != 1:              # old checkpoints (no dilationY) keep loading as before
            cfg["dilationY"] = self.dilation_y
        return cfg


def _dilated_trunk(cin, d):
    return nn.Sequential(
            _conv(cin, 50, 7), nn.ReLU(),  # first layer undilated: sees the full cluster shape
            _conv(50, 40, 5, d), nn.ReLU(),
            _conv(40, 40, 5, d), nn.ReLU(),
            _conv(40, 30, 5, d), nn.ReLU(),
            _conv(30, 30, 3, d), nn.ReLU(),
        )


class DeepCoreUNet(DeepCoreNet):
    """Small encoder-decoder: x is downsampled by 2 and 4 (y is kept: it already has 100 um pixels), then
    upsampled back with skip connections, so every output pixel sees the whole window in x while the
    output keeps the 25 um granularity. Works for any window size (also 30 x 30)."""
    arch = "unet"

    def _make_trunk(self, cin, width=32):
        w = int(width)
        self.width = w
        self.trunk_out = 30
        self.enc0 = nn.Sequential(_conv(cin, w, 7), nn.ReLU(), _conv(w, w, 5), nn.ReLU())
        self.enc1 = nn.Sequential(_conv(w, 2 * w, 5, stride=(2, 1)), nn.ReLU(), _conv(2 * w, 2 * w, 5), nn.ReLU())
        self.enc2 = nn.Sequential(_conv(2 * w, 3 * w, 5, stride=(2, 1)), nn.ReLU(), _conv(3 * w, 3 * w, 5), nn.ReLU(),
                                  _conv(3 * w, 3 * w, 5, (2, 1)), nn.ReLU())
        self.dec1 = nn.Sequential(_conv(5 * w, 2 * w, 5), nn.ReLU())
        self.dec0 = nn.Sequential(_conv(3 * w, 30, 5), nn.ReLU(), _conv(30, 30, 3), nn.ReLU())
        return nn.Identity()

    def features(self, x):
        s0 = self.enc0(x)
        s1 = self.enc1(s0)
        b = self.enc2(s1)
        u1 = F.interpolate(b, size=s1.shape[-2:], mode="nearest")
        u1 = self.dec1(torch.cat([u1, s1], dim=1))
        u0 = F.interpolate(u1, size=s0.shape[-2:], mode="nearest")
        return self.dec0(torch.cat([u0, s0], dim=1))

    def config(self):
        return dict(super().config(), width=self.width)


class DeepCoreHybrid(DeepCoreUNet):
    """Two trunks on the same input, features concatenated (30 + 30 channels) before the usual heads:
    the dilated trunk keeps full 25 um resolution in x over ~3 mm (dilation 8: best phi), the unet trunk
    sees the whole window in y at full resolution (best eta). ONNX inputs and outputs are unchanged."""
    arch = "hybrid"

    def _make_trunk(self, cin, width=32, dilation=8, dilation_y=1):
        super()._make_trunk(cin, width)                       # unet branch: enc0 ... dec0, 30 channels
        self.dilation, self.dilation_y = int(dilation), int(dilation_y)
        self.branch_d = _dilated_trunk(cin, (self.dilation, self.dilation_y))
        self.trunk_out = 60
        return nn.Identity()

    def features(self, x):
        return torch.cat([super().features(x), self.branch_d(x)], dim=1)

    def config(self):
        return dict(super().config(), dilation=self.dilation, dilationY=self.dilation_y)


_ARCH_CLASS = {"v22": DeepCoreNet, "dilated": DeepCoreNetDilated, "unet": DeepCoreUNet, "hybrid": DeepCoreHybrid}


def build_model(arch="v22", lay_num=4, jet_eta_scale=DEFAULT_JET_ETA_SCALE, jet_pt_scale=DEFAULT_JET_PT_SCALE,
                dilation=None, width=32, dilation_y=1, target_layers=1):
    if arch not in _ARCH_CLASS:
        raise ValueError("unknown architecture %s (choose from %s)" % (arch, ", ".join(ARCHS)))
    if dilation is None:
        dilation = 8 if arch == "hybrid" else 4
    kw = {"v22": {}, "dilated": dict(dilation=dilation, dilation_y=dilation_y), "unet": dict(width=width),
          "hybrid": dict(width=width, dilation=dilation, dilation_y=dilation_y)}[arch]
    return _ARCH_CLASS[arch](lay_num=lay_num, jet_eta_scale=jet_eta_scale, jet_pt_scale=jet_pt_scale,
                             target_layers=target_layers, **kw)


def model_from_config(cfg, lay_num=4):
    """model for a checkpoint config; checkpoints without 'arch' are DeepCore 2.2 without jet scaling."""
    cfg = cfg or {}
    return build_model(arch=cfg.get("arch", "v22"), lay_num=cfg.get("layNum", lay_num),
                       jet_eta_scale=cfg.get("jetEtaScale", 1.0), jet_pt_scale=cfg.get("jetPtScale", 1.0),
                       dilation=cfg.get("dilation"), width=cfg.get("width", 32),
                       dilation_y=cfg.get("dilationY", 1), target_layers=cfg.get("targetLayers", 1))


def load_state_tiled(model, state):
    """Load a checkpoint into a model that may have more output layers (e.g. a one-layer DeepCore into a two-layer
    one): tensors of equal shape are copied; output-layer tensors whose first dimension is a multiple of the stored
    one are tiled (the layer-3 slots start from the layer-2 weights). Returns the names that were tiled."""
    own = model.state_dict()
    tiled = []
    for k, v in state.items():
        if k not in own:
            raise KeyError("unexpected tensor %s in the checkpoint" % k)
        t = own[k]
        if t.shape == v.shape:
            own[k] = v
        elif t.dim() == v.dim() and t.shape[1:] == v.shape[1:] and t.shape[0] % v.shape[0] == 0:
            own[k] = v.repeat(t.shape[0] // v.shape[0], *([1] * (v.dim() - 1)))
            tiled.append(k)
        else:
            raise ValueError("shape mismatch for %s: checkpoint %s, model %s" % (k, tuple(v.shape), tuple(t.shape)))
    model.load_state_dict(own)
    return tiled


def receptive_field(model, nx, ny, device="cpu"):
    """(extent in x, extent in y) in pixels of the input region that influences the central output pixel
    (measured with the gradient, so it is exact for the architecture, independent of the weights)."""
    m = build_model(lay_num=model.lay_num, **{k: v for k, v in dict(
        arch=model.arch, dilation=getattr(model, "dilation", None), width=getattr(model, "width", 32),
        dilation_y=getattr(model, "dilation_y", 1), target_layers=getattr(model, "target_layers", 1)).items()})
    m = m.to(device).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(0.01)
    x = torch.zeros(1, m.lay_num, nx, ny, device=device, requires_grad=True)
    par, _ = m(x, torch.zeros(1, device=device), torch.zeros(1, device=device))
    par[0, nx // 2, ny // 2].sum().backward()
    g = x.grad[0].abs().sum(0)
    xs, ys = torch.nonzero(g.sum(1)).flatten(), torch.nonzero(g.sum(0)).flatten()
    return int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


class DeepCoreExport(nn.Module):
    """Wrapper with the interface of the TensorFlow graph used by CMSSW DeepCoreSeedGenerator:
    inputs  input_1 = jet eta [N,1], input_2 = jet pt [N,1] (raw, GeV), input_3 = clusters [N,X,Y,L] (channels last)
    The jet-input scaling of the training (jetEtaScale, jetPtScale) is applied inside the network, so it is
    part of the exported graph.
    outputs output_node0 = par [N,X,Y,ov,par+1], output_node1 = probability [N,X,Y,ov,2] (after sigmoid),
            ov = Nover (one-layer) or 2 x Nover (two-layer: layer-2 slots, then layer-3 slots)"""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, input_1, input_2, input_3):
        par, logit = self.net(input_3.permute(0, 3, 1, 2), input_1[:, 0], input_2[:, 0])
        return par, torch.sigmoid(logit)


# ------------------------------------------------------------------------------------------------
# losses (same maths as the TF/Keras version)
# ------------------------------------------------------------------------------------------------
def loss_par(pred, target, mean, inv_sd):
    """loss_mse_select_clipped: standardized, clipped at +-5 sigma, weighted by the zero_flag column."""
    wei = target[..., -1:]
    p = (pred[..., :-1] - mean) * inv_sd
    t = (target[..., :-1] - mean) * inv_sd
    out = torch.clamp(p - t, -5., 5.) ** 2 * wei
    return out.sum() / (wei.sum() * (pred.shape[-1] - 1) + 1e-5)  # (pred.shape[-1]-1) = parNum = 5


def loss_prob(logit, target_prob, wei, soft=False, pos_weight=10.):
    """loss_ROI_crossentropy (soft=False) / loss_ROIsoft_crossentropy (soft=True).
    weighted_cross_entropy_with_logits(pos_weight) == BCEWithLogits(pos_weight)."""
    pw = torch.as_tensor(pos_weight, dtype=logit.dtype, device=logit.device)
    bce = F.binary_cross_entropy_with_logits(logit[..., 0:1], target_prob, pos_weight=pw, reduction="none")
    if soft:
        w = wei + 0.01
        return (bce * w).sum() / w.sum()
    return (bce * wei).sum() / (wei.sum() + 1e-5)


# ------------------------------------------------------------------------------------------------
# input files
# ------------------------------------------------------------------------------------------------
# uproot >= 5 reads plain paths through fsspec, whose event loop runs in a background thread of the
# process that opened the first file. DataLoader workers are forked from that process: the thread does not
# exist in the child, and the first read in a worker can wait forever (0% CPU, "DataLoader timed out").
# Local and FUSE paths (/eos/..., /afs/..., /tmp/...) are therefore read with the synchronous memory-map
# source, and worker_init() resets fsspec in every worker for the remote (root://) paths.
def _uproot_opts(path):
    if "://" not in str(path) or str(path).startswith("file:"):
        return dict(handler=uproot.source.file.MemmapSource)
    return {}


def worker_init(_worker_id=None):
    """DataLoader worker_init_fn: fresh fsspec event loop / lock after fork."""
    try:
        import fsspec.asyn
        fsspec.asyn.reset_lock()
    except Exception:
        pass


def tree_cycles(filename):
    with uproot.open(filename, **_uproot_opts(filename)) as f:
        if INPUT_MODULE not in f:
            return []
        cyc = []
        for k in f[INPUT_MODULE].keys(cycle=True, recursive=False):
            name, _, c = k.partition(";")
            if name == INPUT_TREE and c:
                cyc.append(int(c))
    return sorted(set(cyc))


def tree_sources(pattern, cycles_mode="latest"):
    """glob pattern (or comma-separated list) -> list of dict(file, tree, start, stop, n)."""
    files = []
    for p in pattern.split(","):
        files += sorted(glob.glob(os.path.expandvars(os.path.expanduser(p.strip()))))
    out = []
    for fn in files:
        cyc = tree_cycles(fn)
        if not cyc:
            print("WARNING: no {}/{} in {}, skipped".format(INPUT_MODULE, INPUT_TREE, fn))
            continue
        if cycles_mode == "latest":
            cyc = cyc[-1:]
        for c in cyc:
            obj = "{}/{};{}".format(INPUT_MODULE, INPUT_TREE, c)
            with uproot.open(fn, **_uproot_opts(fn)) as f:
                n = f[obj].num_entries
            out.append(dict(file=fn, tree=obj, start=0, stop=n, n=n))
    return out


def split_sources(sources, val_frac):
    """Use the last val_frac of the entries of each tree for validation (like Keras validation_split)."""
    train, val = [], []
    for s in sources:
        cut = s["start"] + int(round((s["stop"] - s["start"]) * (1 - val_frac)))
        train.append(dict(s, stop=cut, n=cut - s["start"]))
        val.append(dict(s, start=cut, n=s["stop"] - cut))
    return [s for s in train if s["n"] > 0], [s for s in val if s["n"] > 0]


def n_entries(sources):
    return sum(s["n"] for s in sources)


def window_shape(sources):
    """(jetDimX, jetDimY, nLayers) read from the first entry."""
    s = sources[0]
    with uproot.open(s["file"], **_uproot_opts(s["file"])) as f:
        a = f[s["tree"]]["cluster_measured"].array(library="np", entry_start=s["start"], entry_stop=s["start"] + 1)
    a = np.asarray(a[0]) if a.dtype == object else a[0]
    return tuple(a.shape)


def _as_regular(arr):
    if arr.dtype == object:
        arr = np.stack([np.asarray(a) for a in arr])
    return arr


def read_chunks(source, branches, step_size, lay_num):
    """yield dicts of float32 numpy arrays for one source."""
    for chunk in uproot.iterate({source["file"]: source["tree"]}, branches, step_size=step_size,
                                **_uproot_opts(source["file"]),
                                library="np", entry_start=source["start"], entry_stop=source["stop"]):
        out = {b: _as_regular(chunk[b]) for b in branches}
        if "cluster_measured" in out:
            out["cluster_measured"] = out["cluster_measured"][..., :lay_num]
        yield {b: v.astype(np.float32, copy=False) for b, v in out.items()}


class DeepCoreDataset(torch.utils.data.IterableDataset):
    """Streams events from ROOT files; each DataLoader worker reads a different subset of the trees.
    Shuffling is done within a buffer of `shuffle_buffer` events (0 = no shuffling)."""

    def __init__(self, sources, lay_num, with_target=True, step_size=256, shuffle_buffer=0, seed=0, target_layers=1):
        super().__init__()
        self.sources, self.lay_num, self.with_target = sources, lay_num, with_target
        self.target_layers = target_layers
        self.step_size, self.shuffle_buffer, self.seed = step_size, shuffle_buffer, seed
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    def _events(self, sources):
        branches = BRANCHES_IN + (target_branches(self.target_layers) if self.with_target else [])
        two = self.with_target and self.target_layers == 2
        for s in sources:
            for c in read_chunks(s, branches, self.step_size, self.lay_num):
                for i in range(len(c["jet_pt"])):
                    ev = (c["cluster_measured"][i].transpose(2, 0, 1),  # [L, X, Y]
                          c["jet_eta"][i], c["jet_pt"][i])
                    if self.with_target:
                        tp, pr = c["trackPar"][i], c["trackProb"][i]
                        if two:   # [X, Y, 2*ov, ...]: layer-2 slots, then layer-3 slots
                            tp = np.concatenate([tp, c["trackPar_L3"][i]], axis=2)
                            pr = np.concatenate([pr, c["trackProb_L3"][i]], axis=2)
                        ev += (tp, pr[..., None], tp[..., -1:])
                    yield ev

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        srcs = self.sources
        rng = np.random.default_rng(self.seed + 1000 * self.epoch + (info.id if info else 0))
        if self.shuffle_buffer:
            srcs = [srcs[i] for i in rng.permutation(len(srcs))]
        if info is not None:
            srcs = srcs[info.id::info.num_workers]
        if not self.shuffle_buffer:
            yield from self._events(srcs)
            return
        buf = []
        for ev in self._events(srcs):
            buf.append(ev)
            if len(buf) >= self.shuffle_buffer:
                yield buf.pop(rng.integers(len(buf)))
        rng.shuffle(buf)
        yield from buf


def to_device(batch, device):
    return [torch.as_tensor(np.asarray(b) if not torch.is_tensor(b) else b).to(device, non_blocking=True)
            for b in batch]


def require_l3(sources):
    """stop with a clear message if the ntuples have no layer-3 targets (two-layer DeepCore)."""
    for s in sources:
        with uproot.open(s["file"], **_uproot_opts(s["file"])) as f:
            if "trackPar_L3" not in f[s["tree"]]:
                raise SystemExit("ERROR: %s has no trackPar_L3: make the ntuples with layer3Targets = True" % s["file"])


def load_arrays(sources, lay_num, with_target=True, max_events=-1, target_layer=2):
    """Read everything into memory (testing). Returns dict of numpy arrays, channels-last as in the ntuple.
    target_layer = 3: the layer-3 targets (trackPar_L3, trackProb_L3), returned as trackPar / trackProb."""
    tb = BRANCHES_TGT_L3 if target_layer == 3 else BRANCHES_TGT
    branches = BRANCHES_IN + (tb if with_target else [])
    if with_target and target_layer == 3:
        require_l3(sources)
    parts = {b: [] for b in branches}
    n = 0
    for s in sources:
        for c in read_chunks(s, branches, 256, lay_num):
            k = len(c["jet_pt"]) if max_events < 0 else min(len(c["jet_pt"]), max_events - n)
            for b in branches:
                parts[b].append(c[b][:k])
            n += k
            if 0 <= max_events <= n:
                break
        if 0 <= max_events <= n:
            break
    out = {b: np.concatenate(v) for b, v in parts.items()}
    if with_target and target_layer == 3:
        out["trackPar"], out["trackProb"] = out.pop("trackPar_L3"), out.pop("trackProb_L3")
    return out


# ------------------------------------------------------------------------------------------------
# normalization of the track parameters (computed on the Phase-2 sample, saved in the checkpoint)
# ------------------------------------------------------------------------------------------------
def compute_norm(sources, lay_num, n_events=300):
    """mean and standard deviation of (dx, dy, deta, dphi, pt) over the pixels with weight (zero_flag) = 1."""
    s1 = np.zeros(PAR_NUM)
    s2 = np.zeros(PAR_NUM)
    cnt = 0
    seen = 0
    for s in sources:
        for c in read_chunks(s, ["trackPar"], 64, lay_num):
            tp = c["trackPar"].reshape(-1, PAR_NUM + 1)
            sel = tp[:, -1] > 0
            v = tp[sel, :PAR_NUM].astype(np.float64)
            s1 += v.sum(0)
            s2 += (v ** 2).sum(0)
            cnt += len(v)
            seen += len(c["trackPar"])
            if seen >= n_events:
                break
        if seen >= n_events:
            break
    if cnt == 0:
        print("WARNING: no weighted pixels found, using the Phase-1 normalization")
        return dict(PHASE1_NORM)
    mean = s1 / cnt
    sd = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 1e-12))
    mean[:4] = 0.  # position/angle offsets are centred by construction, as in the original loss
    return dict(mean=mean.tolist(), sd=sd.tolist())


def norm_tensors(norm, device):
    mean = torch.tensor(norm["mean"], dtype=torch.float32, device=device)
    inv_sd = 1. / torch.tensor(norm["sd"], dtype=torch.float32, device=device)
    return mean, inv_sd


# ------------------------------------------------------------------------------------------------
# helpers shared by training (extra validation) and testing
# ------------------------------------------------------------------------------------------------
def prop_on_layer(x1, y1, eta, phi, eta_jet, lay, geom):
    """linear propagation from layer 2 to layer `lay` (0-3), in pixel units; plotting only."""
    g = GEOMETRY[geom]
    theta_jet = 2 * math.atan(math.exp(-eta_jet))
    theta = 2 * math.atan(math.exp(-(eta + eta_jet)))
    dist = g["layerR"][lay] - g["layerR"][1]
    distx, disty = dist / g["pitchX"], dist / g["pitchY"]
    y_out = disty * math.sin(theta - theta_jet) / (math.sin(theta_jet) * math.sin(theta)) + y1
    x_out = distx * math.tan(-phi) + x1
    return x_out, y_out


def eff_fake_counts(par_pred, prob_pred, tpar, tprob, prob_thr, lay_dist=3, near=2, cuts=(4, 8)):
    """Counts behind eff_fake() for one batch; add them over batches, then call eff_fake_rates().

    prediction  (pixel, slot) with prob > prob_thr
    true track  a crossing point: tprob == 1
    chi2        distance between predicted and true (x, y, eta, phi), in the units of trackPar
    A prediction is compared with the targets stored at ITS OWN pixel (filled within +-near pixels of a crossing):
      fake   no target at that pixel (any slot) has chi2 <= cut. 'empty' counts those where there is no target at all
      found  a true track with at least one prediction assigned to it; each prediction is assigned to one track only
             (the smallest chi2), so a single prediction cannot find two close tracks
    """
    ang = math.atan(2 / float(lay_dist * 3))

    def chi2_of(p, t):
        d = p[..., :4] - t[..., :4]
        return d[..., 0] ** 2 + d[..., 1] ** 2 + (d[..., 2] ** 2 + d[..., 3] ** 2) / ang

    X, Y, S = tprob.shape[1:4]
    is_p = prob_pred > prob_thr
    w, x, y, s = np.nonzero(is_p)                                    # predictions
    tgt = tpar[w, x, y]                                              # [P, slot, 6]
    has = tgt[..., -1] > 0
    best = np.where(has, chi2_of(par_pred[w, x, y, s][:, None], tgt), np.inf).min(axis=1) if len(w) else np.zeros(0)
    tw, tx, ty, ts = np.nonzero(tprob == 1)                          # true crossing points
    own = tpar[tw, tx, ty, ts]
    pid, tid, c2 = [], [], []
    for dx in range(-near, near + 1):
        for dy in range(-near, near + 1):
            k = np.nonzero((tx + dx >= 0) & (tx + dx < X) & (ty + dy >= 0) & (ty + dy < Y))[0]
            a, b, c = tw[k], tx[k] + dx, ty[k] + dy
            t = tpar[a, b, c]                                        # targets at the neighbouring pixel
            # same track = same eta, phi and pT (they do not depend on the pixel)
            same = (t[..., -1] > 0) & np.all(np.abs(t[..., 2:5] - own[k][:, None, 2:5]) < 1e-5, axis=-1)
            j = same.argmax(axis=1)
            chi = chi2_of(par_pred[a, b, c], t[np.arange(len(k)), j][:, None])
            r, q = np.nonzero(is_p[a, b, c] & same.any(axis=1)[:, None])
            pid.append(np.ravel_multi_index((a[r], b[r], c[r], q), is_p.shape))
            tid.append(k[r])
            c2.append(chi[r, q])
    pid, tid, c2 = np.concatenate(pid), np.concatenate(tid), np.concatenate(c2)
    o = np.argsort(c2, kind="stable")
    _, first = np.unique(pid[o], return_index=True)                  # smallest chi2 of each prediction
    tid, c2 = tid[o][first], c2[o][first]
    n = dict(windows=len(tprob), true=len(tw), pred=len(w), empty=int((~has.any(axis=1)).sum()))
    for c in cuts:
        n["found_%d" % c] = len(np.unique(tid[c2 <= c]))
        n["fake_%d" % c] = int((best > c).sum())
    return n


def eff_fake_rates(n, cuts=(4, 8)):
    """eff = found / true tracks, fake = fake / predictions (both in 0-1; nan if there is nothing to divide by)."""
    div = lambda a, b: a / b if b else float("nan")
    res = {}
    for c in cuts:
        res["eff_%d" % c] = div(n["found_%d" % c], n["true"])
        res["fake_%d" % c] = div(n["fake_%d" % c], n["pred"])
    res["empty"] = div(n["empty"], n["pred"])                        # part of the fake rate far from any true track
    res["pred_per_window"] = div(n["pred"], n["windows"])
    res["true_per_window"] = div(n["true"], n["windows"])
    return res


def eff_fake(par_pred, prob_pred, tpar, tprob, prob_thr, lay_dist=3):
    """Efficiency and fake rate of one set of windows."""
    return eff_fake_rates(eff_fake_counts(par_pred, prob_pred, tpar, tprob, prob_thr, lay_dist))
