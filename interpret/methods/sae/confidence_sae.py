# interpret/methods/sae/confidence_sae.py: discover SAE latents that have the potential to track model confidence.

import math
import numpy as np
import random
import torch
from einops import rearrange
from pathlib import Path
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.transforms import ScaledTranslation
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import gaussian_blur
from interpret.data import DeviceLoader
from interpret.methods.linear_probe import LinearProbe
from interpret.methods.sae.sae_utils import label_concepts, train_sae

REPORT_EVERY = 50  # candidate-loop rounds between progress prints of unfilled buckets

class ConfidenceSAE:
    def __init__(self, activation_datasets, model, device, data_cfg, seed, method_cfg, linear_probe_cfg, batch_size, dataset_name, results_dir, wandb_dir):
        self._activation_datasets = activation_datasets  
        self._model = model  
        self._device = device
        self._mean = torch.tensor(data_cfg["mean"]).reshape(3, 1, 1).to(device)
        self._std = torch.tensor(data_cfg["std"]).reshape(3, 1, 1).to(device)
        self._seed = seed  # only for the fold splitter (the seeding policy is in main() of interpret.py)
        self._batch_size = batch_size  # batch size of the candidate loop and the forward pass
        # this dataset's stratification field, picked from its per-dataset entry
        sae_train_cfg = {**method_cfg["train"], "stratify": method_cfg["train"]["stratify"][dataset_name]}
        self._cfg = {**method_cfg, "train": sae_train_cfg}
        self._linear_probe_cfg = linear_probe_cfg
        self._dataset_name = dataset_name  # for the W&B run
        self._results_dir = Path(results_dir)  # this run's folder, where the SAE weights are saved
        self._wandb_dir = Path(wandb_dir)  # the W&B files go under /data, not the repo (see AGENTS.md)
        self.results = None  # set by run(), the results contract is in run_pipeline of interpret.py

    # high level steps of run:
    # - train an SAE on the training fold
    # - define labelling experiments: each pairs the SAE codes of some tiles with a target value per tile
    #    perturbation experiments (one per perturbation type) target the measured intensity, probe experiments (entropy, correct) target the probe outputs
    # - run every labelling experiment on the trained SAE: correlate each latent's code with the target to label the latent
    def run(self):
        layer_name = list(self._activation_datasets.keys())[self._cfg["layer"]]  # the kept layer, by index in forward order
        activation_dataset = self._activation_datasets[layer_name]

        # -------------------------------------------------------------------------------------------------
        # TRAIN SAE
        # -------------------------------------------------------------------------------------------------

        tiles = activation_dataset.get_block("activations", "cls")  # (N, C) on the device
        all_labels = activation_dataset.get_block("labels", to_device=False)  # {field: (N,)} on the CPU
        run_name = f"confidence_sae-{self._dataset_name}-{layer_name}"
        weights_path = self._results_dir / "confidence_sae_weights.pt"  # not sae_weights.pt, which full_image_sae writes here
        sae, train_indices, val_indices = train_sae(tiles, all_labels, self._cfg["train"], self._cfg["model"], self._seed, run_name, self._wandb_dir, weights_path)  # (N_train,), (n_val,) the training and validation tiles


        # -------------------------------------------------------------------------------------------------
        # LABEL THE SAE CHANNELS
        # -------------------------------------------------------------------------------------------------
        
        # labelling-experiment-name to (SAE codes of its tiles, target value of each tile)
        # e.g. "blur": (codes of the blurred tiles (n_blur, dict_size), measured intensity of each blurred tile (n_blur,))
        # probe experiments follow the same shape, e.g. "entropy": (codes of the validation tiles (n_val, dict_size), entropy of each tile's prediction (n_val,))
        perturbation_experiments, debug = self._perturbation_experiments(activation_dataset, layer_name, sae, val_indices)
        probe_experiments = self._probe_experiments(activation_dataset, layer_name, sae, tiles, all_labels, train_indices, val_indices)
        labelling_experiments_data = perturbation_experiments | probe_experiments

        # label each experiment's embeddings with its targets, then keep the top_k latents by absolute correlation
        labelling_results = {}  # experiment name to its embeddings, target, signed correlation per latent, and the top_k latents with their correlations
        for name, (embeddings, values) in labelling_experiments_data.items():
            signed = label_concepts(embeddings, values.unsqueeze(1), [name])["correlations"][:, 0]  # (dict_size,) one label gives a (dict_size, 1) matrix ie index out column 0 to obtain a vector
            top_latent_indices = signed.abs().topk(self._cfg["top_k"]).indices  # (top_k,) latents with the largest absolute correlation
            labelling_results[name] = {"embeddings": embeddings, "target": values, "correlations": signed, "top_latents": top_latent_indices.tolist(), "top_latent_correlations": signed[top_latent_indices].tolist()}

        # partition the top latents into specific (in the top of exactly one experiment) and shared (in the top of two or more)
        experiment_names = self._cfg["perturbations"]["methods"] + self._cfg["probe"]["methods"]
        types_per_latent = {}  # latent to the experiments whose top latents include it
        for name in experiment_names:
            for latent in labelling_results[name]["top_latents"]:
                if latent not in types_per_latent:
                    types_per_latent[latent] = []
                types_per_latent[latent].append(name)
        specific = {}  # latent to its one experiment, in a list
        shared = {}  # latent to the two or more experiments, in a list
        for latent, names in types_per_latent.items():
            if len(names) == 1:
                specific[latent] = names
            else:
                shared[latent] = names

        self.results = {"layer_name": layer_name, "labelling_results": labelling_results, "specific": specific, "shared": shared, "debug": debug}

    # perturbs validation tiles per type until each intensity bucket holds one tile of every batch, then returns each type's SAE codes against its intensity
    # also returns the first kept tile per (type, bucket) for the debug plot
    def _perturbation_experiments(self, activation_dataset, layer_name, sae, val_indices):
        # each type walks the validation set in batches of num_buckets tiles, each tile kept in a distinct bucket of its type
        coverage = self._cfg["perturbations"]["coverage"]
        num_buckets = coverage["buckets"]  # per type
        kept = {}  # type name to (kept perturbed tiles on the device, their intensities)
        for name in self._cfg["perturbations"]["methods"]:
            low, high = self._cfg["perturbations"]["strength_ranges"][name]  # this type's range from the config
            cap = coverage["cap"][name]  # this type's highest kept intensity
            loader = DeviceLoader(activation_dataset, self._device, val_indices, num_buckets, shuffle=True)  # one pass over the validation set per type in steps of num_buckets
            perturbed_tiles, kept_intensities = [], []  # one entry per kept tile of this type, on the device until the forward pass
            for b, batch in enumerate(loader):
                images = batch["image"]  # (K, 3, H, W) rgb tiles in [0, 1]
                pending = set(range(len(images)))  # tiles of this batch still without a kept perturbation
                filled_buckets = set()  # buckets that already hold a tile of this batch
                rounds = 0
                # resample until every tile of the batch has a perturbation in a distinct bucket, so every type keeps the same tiles (= the entire validation set)
                while len(pending) > 0:
                    rounds += 1
                    if rounds % REPORT_EVERY == 0:
                        print(f"{name} batch {b}: {len(pending)} tiles pending, unfilled buckets {[k for k in range(num_buckets) if k not in filled_buckets]}")
                    for i in sorted(pending):  # fixed order, so the random draws per tile are reproducible
                        strength = random.uniform(low, high)  # seeded by set_seeds in run_pipeline
                        perturbed = self._perturb(batch, i, name, strength)  # (3, H, W) in (-inf, inf), no assumed scale as we may implement a diverse set of perturbations
                        intensity = (perturbed - images[i]).abs().mean().item()  # in [0, inf): some perturbations may leave the perturbed tile outside [0, 1] which can drive the intensity above [0, 1] (not below because we take absolute values)
                        bucket = self._get_bucket_index(intensity, cap)
                        if intensity < cap and bucket not in filled_buckets:
                            perturbed_tiles.append(perturbed)  # (3, H, W) on the device
                            kept_intensities.append(intensity)
                            filled_buckets.add(bucket)
                            pending.discard(i)
            kept[name] = (perturbed_tiles, kept_intensities)
        
        debug = {}
        hook_storage = {}
        self._model.register_interpretability_hooks(hook_storage)
        experiments = {}  # type name to (SAE codes (n_val, dict_size), intensity (n_val,))
        for name, (perturbed_tiles, kept_intensities) in kept.items():
            cap = coverage["cap"][name]
            debug[name] = [None] * num_buckets
            # the first kept tile of each bucket, for the debug plot
            for tile, intensity in zip(perturbed_tiles, kept_intensities):
                bucket = self._get_bucket_index(intensity, cap)
                if debug[name][bucket] is None:
                    # perturbed range is unknown, so clamp to [0, 1]: strong perturbations visually saturate here
                    # instead of byte() wrapping out-of-range values, which is the honest display of a very strong perturbation
                    debug[name][bucket] = {"tile": (tile.clamp(0, 1) * 255).byte().cpu(), "intensity": intensity}  # (3, H, W) uint8

            # forward pass over this type's kept tiles, in batches of extract.batch_size
            codes = []  # one (K, dict_size) CPU tensor per chunk, K = batch_size except the last chunk (the remainder)
            for start in range(0, len(perturbed_tiles), self._batch_size):
                perturbed_batch = torch.stack(perturbed_tiles[start:start + self._batch_size])  # (K, 3, H, W) the perturbed tiles
                normalized = (perturbed_batch - self._mean) / self._std  # (K, 3, H, W) the model input
                hook_storage.clear()  # the hooks hold this dict, so clear it in place
                with torch.inference_mode():
                    self._model(normalized)
                    cls = hook_storage[layer_name]["cls"]  # (K, 1, C) the CLS group of the kept layer
                    assert cls.shape[1] == 1, f"'cls' has {cls.shape[1]} tokens at {layer_name}, expected 1"
                    cls = cls.squeeze(1)  # (K, C)
                    sae_codes = sae.encode(cls).cpu()  # (K, dict_size) on the CPU
                    codes.append(sae_codes)
            experiments[name] = (torch.cat(codes), torch.tensor(kept_intensities))
        return experiments, debug

    # probes the validation tiles for entropy and correctness, then returns the SAE codes of the validation tiles against each probe output
    def _probe_experiments(self, activation_dataset, layer_name, sae, tiles, all_labels, train_indices, val_indices):
        target = self._cfg["probe"]["target"][self._dataset_name]
        probe_cfg = {**self._linear_probe_cfg, "targets": {self._dataset_name: [target]}}
        split = (train_indices.tolist(), val_indices.tolist())
        probe = LinearProbe({layer_name: activation_dataset}, self._device, self._seed, probe_cfg, self._dataset_name, split)
        probe.run()

        best_setting = probe.results[probe.VARIANTS_KEY][target][layer_name]["best_setting"]
        key = (target, layer_name, 0, best_setting)  # fold 0 is the only fold (the split is one run on all training tiles)
        probabilities = probe.val_probabilities[key]  # (n_val, K)
        entropy = torch.distributions.Categorical(probs=probabilities).entropy()  # (n_val,) high means unsure
        predictions = probe.val_predictions[key]  # (n_val,) predicted class in val_indices order
        correct = (predictions == all_labels[target][val_indices]).float()  # (n_val,) 1 if the predicted class is the label

        with torch.inference_mode():
            probe_embeddings = sae.encode(tiles[val_indices]).cpu()  # (n_val, dict_size)

        probe_outputs = {"entropy": entropy, "correct": correct}  # (n_val,) each, by name
        experiments = {}  # probe name to (SAE codes (n_val, dict_size), probe output (n_val,))
        for name in self._cfg["probe"]["methods"]:
            experiments[name] = (probe_embeddings, probe_outputs[name])
        return experiments

    # chops a (3, H, W) image into (3, N, side, side) blocks, row-major over the block grid
    def _to_blocks(self, image, side):
        # left of the arrow: we chop the original H and W, each into a grid of blocks times the size inside a block
        # H becomes (block_row, h): block_row counts blocks down the image, h is the row inside a block, with H = block_row * side
        # W becomes (block_col, w): block_col counts blocks across the image, w is the column inside a block, with W = block_col * side
        # this chop is well defined because every H index has exactly one (block_row, h) pair and every pair is exactly one H index, same for W
        # no bytes move here: the memory is still the same row-major line, we only add new index dimensions to read it with
        # the indices now have different jobs: block_row and block_col pick the block, h and w pick the position inside it
        # 
        # right of the arrow: we reorder the indices so block_row and block_col sit next to each other, then merge them into one N index
        # permute only swaps which index is outer and which is inner, which again only changes the metadata (strides), no bytes move
        # the merge is the one step that rewrites memory: blocks are no longer contiguous in the original row-major line, so reshape copies them
        # after that copy each block is laid out contiguously, one block after another, so the result is (3, N, side, side)
        # the reordering is well defined because it is a bijection: the same N index always means the same (block_row, block_col) pair
        # 
        # each parenthesis can only infer one dimension, so we give h and w; a bare name like c is read straight from the input shape
        return rearrange(image, "c (block_row h) (block_col w) -> c (block_row block_col) h w", h=side, w=side)  # (3, N, side, side)

    # inverse of _to_blocks: reassembles (3, N, side, side) blocks into an image of the given shape
    def _from_blocks(self, blocks, shape, side):
        blocks_per_col = int(shape[-2] / side)
        blocks_per_row = int(shape[-1] / side)
        return rearrange(blocks, "c (block_row block_col) h w -> c (block_row h) (block_col w)", block_row=blocks_per_col, block_col=blocks_per_row)  # (3, H, W)

    # moves a fraction of the blocks, the same ones in every channel
    def _shuffle(self, blocks, fraction):
        blocks = blocks.clone()  # for shuffle_1 the blocks are a view of the image, so write to a copy
        n = blocks.shape[1]
        count = round(fraction * n)  # how many blocks move
        image_moving_slots = torch.randperm(n)[:count]  # slots (in the image) of the blocks that will move
        moving_blocks = blocks[:, image_moving_slots, :, :]  # grab the blocks that will be moving
        shuffled = moving_blocks[:, torch.randperm(count), :, :]  # shuffle the moving blocks among themselves
        blocks[:, image_moving_slots, :, :] = shuffled  # put them back into their slots in the image
        return blocks

    # perturbations that simulate loss of confidence in the prediction (if they occurred in real life a human practitioner should say "cant diagnose this with confidence")
    def _perturb(self, batch, i, kind, strength):
        images = batch["image"]  # (B, 3, H, W)
        image = images[i]
        if kind == "blur":
            # kernel_size is the width of the blur's square weight grid, in pixels:
            # why 3 *:    ceil(3 * sigma) pixels from the center to the edge on one side, reaching 3 sigma (see https://en.wikipedia.org/wiki/68%E2%80%9395%E2%80%9399.7_rule)
            # why 2 *:    the same ceil(3 * sigma) reach is mirrored on the other side of the center, so the pixels outside the center total 2 * ceil(3 * sigma)
            # why + 1:    the center pixel itself, which is counted in the width, so the total width is 2 * ceil(3 * sigma) + 1 and the kernel has exactly one center pixel
            kernel_size = 2 * math.ceil(3 * strength) + 1  
            perturbed = gaussian_blur(image, [kernel_size] * 2, [strength] * 2)  # the same sigma on both axes
        elif kind == "brightness":
            perturbed = image * strength
        elif kind == "noise":
            perturbed = image + torch.randn_like(image) * strength  # strength is the noise standard deviation
        elif kind == "saturation":
            perturbed = ColorJitter(saturation=strength)(image)
        elif kind == "hue":
            perturbed = ColorJitter(hue=strength)(image)  # torchvision's hue limit is 0.5
        elif kind.startswith("shuffle_"):
            # kind is shuffle_<side>: blocks of side x side pixels (shuffle_1 is pixels)
            side = int(kind.split("_")[1])
            assert image.shape[-2] % side == 0 and image.shape[-1] % side == 0, f"{kind} needs side to divide H and W evenly"

            blocks = self._to_blocks(image, side)  # (3, N, side, side)
            shuffled = self._shuffle(blocks, strength)  # (3, N, side, side)
            perturbed = self._from_blocks(shuffled, image.shape, side)  # (3, H, W)
        elif kind.startswith("mixed_"):
            # kind is mixed_<side>: a strength fraction of this image's blocks, at random positions, is replaced by the partner's blocks at the same positions
            side = int(kind.split("_")[1])
            assert image.shape[-2] % side == 0 and image.shape[-1] % side == 0, f"{kind} needs side to divide H and W evenly"

            # find partner image for mixing from a different class
            # random order, not the first match, so each pass over the dataloader pairs this image with a different partner
            classes = batch["labels"][self._cfg["train"]["stratify"]]  # (B,) the class of each tile, mix partners must differ in it
            image_class = classes[i]
            other_class = [j for j in range(len(images)) if classes[j] != image_class]  # batch indices of the tiles from another class
            partner = random.choice(other_class)  # a uniformly random one of them
            
            blocks = self._to_blocks(image, side)  # (3, N, side, side)
            partner_blocks = self._to_blocks(images[partner], side)  # (3, N, side, side)
            count = round(strength * partner_blocks.shape[1])  # how many blocks come from the partner
            partner_slots = torch.randperm(blocks.shape[1])[:count]  # random slots in the original image
            mixed = blocks.clone()  # blocks is a view for side 1, so write to a copy
            mixed[:, partner_slots] = partner_blocks[:, partner_slots]
            perturbed = self._from_blocks(mixed, image.shape, side)  # (3, H, W)

        assert perturbed.shape == image.shape, f"{kind} changed the tile shape to {tuple(perturbed.shape)}"

        return perturbed

    # bucket i covers [i * bucket_width, (i + 1) * bucket_width), e.g. with cap 0.2 and 10 buckets, bucket_width is 0.02 so 0.05 sits in bucket 2
    def _get_bucket_index(self, intensity, cap):
        bucket_width = cap / self._cfg["perturbations"]["coverage"]["buckets"]
        return math.floor(intensity / bucket_width)

    # -------------------------------------------------------------------------------------------------
    # PLOTTING
    # -------------------------------------------------------------------------------------------------

    def plot(self):
        layer_name = self.results["layer_name"]
        labelling_results = self.results["labelling_results"]
        figures = {}

        # one row per experiment: the histogram of every latent's signed correlation over a fixed [-1, 1] axis, the top latents as orange markers
        figure = Figure(figsize=(8, 2.4 * len(labelling_results)), constrained_layout=True)
        axes = figure.subplots(len(labelling_results), 1, sharex=True, squeeze=False)
        for axis, (name, experiment) in zip(axes[:, 0], labelling_results.items()):
            axis.hist(experiment["correlations"].numpy(), bins=50, range=(-1, 1), color="tab:blue", alpha=0.6)  # (dict_size,)
            axis.axvline(0, color="black", linewidth=0.8)
            axis.set_xlim(-1, 1)
            axis.set_title(name, loc="left")
            axis.set_ylabel("latents")
            axis.spines[["top", "right"]].set_visible(False)
            top = experiment["top_latent_correlations"]
            axis.plot(top, [0] * len(top), "o", color="tab:orange", markersize=6, clip_on=False, label=f"top {len(top)} latents")
            axis.legend(frameon=False)
        axes[-1, 0].set_xlabel("signed correlation")
        figure.suptitle(f"{layer_name}: latents' correlation with perturbation intensity and probe labels")
        figures["debug_correlations"] = figure

        # the found latents: one row per experiment, one column per latent (specific ones first), each cell its signed correlation with that row's target
        types_per_latent = {**self.results["specific"], **self.results["shared"]}  # latent to the experiments it is top for
        found = sorted(types_per_latent, key=lambda latent: len(types_per_latent[latent]))  # specific (one experiment) before shared (several)
        row_names = list(labelling_results)  # one row per experiment
        matrix = torch.stack([labelling_results[name]["correlations"][found] for name in row_names]).numpy()  # (num_rows, num_found)
        col_labels = [f"{latent}: {', '.join(types_per_latent[latent])}" for latent in found]
        figure = Figure(figsize=(0.6 * len(found) + 3, 0.9 * len(row_names) + 3), constrained_layout=True)
        axis = figure.subplots()
        axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        axis.set_yticks(range(len(row_names)), row_names)
        axis.set_xticks(range(len(found)), col_labels, rotation=90)
        for i in range(len(row_names)):
            for j in range(len(found)):
                axis.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=9)
        # green border on each cell where the latent is in that experiment's top-k: a column with several borders is shared
        for j, latent in enumerate(found):
            for name in types_per_latent[latent]:
                axis.add_patch(Rectangle((j - 0.5, row_names.index(name) - 0.5), 1, 1, fill=False, edgecolor="limegreen", linewidth=4))
        # integer count of green borders per column, placed below the rotated x tick labels (offset by their longest length in points)
        label_points = 0.55 * 10 * max(len(label) for label in col_labels) + 6
        below_labels = axis.get_xaxis_transform() + ScaledTranslation(0, -label_points / 72, figure.dpi_scale_trans)
        for j, latent in enumerate(found):
            axis.text(j, 0, str(len(types_per_latent[latent])), transform=below_labels, ha="center", va="top", fontsize=9)
        figure.suptitle(f"{layer_name}: found latents and their correlations per experiment")
        figures["found_latents"] = figure

        # latents with |r| >= 0.6 (at least 36% of variance) in at least two experiments, sorted by how many; cells below the threshold are blank
        strong = 0.6
        row_names = list(labelling_results)
        correlations = torch.stack([labelling_results[name]["correlations"] for name in row_names], dim=1)  # (dict_size, num_rows)
        passing = correlations.abs() >= strong
        latents = passing.sum(1).ge(2).nonzero().flatten()  # latents passing in at least two experiments
        latents = latents[passing[latents].sum(1).argsort(descending=True)]
        counts = passing[latents].sum(1).tolist()
        matrix = correlations[latents].masked_fill(~passing[latents], float("nan")).numpy()  # (num_latents, num_rows)
        figure = Figure(figsize=(0.6 * len(row_names) + 4, 0.35 * len(latents) + 2.5), constrained_layout=True)
        count_axis, axis = figure.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1, len(row_names)]})
        count_axis.set_yticks(range(len(latents)), [str(latent) for latent in latents.tolist()])
        count_axis.set_xticks([0], ["count"])
        count_axis.set_xlim(-0.5, 0.5)
        for i, count in enumerate(counts):
            count_axis.text(0, i, str(count), ha="center", va="center", fontsize=9)
        axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        axis.set_xticks(range(len(row_names)), row_names, rotation=90)
        for i in range(len(latents)):
            for j in range(len(row_names)):
                if passing[latents[i], j]:
                    axis.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=9)
        figure.suptitle(f"{layer_name}: latents with |r| >= {strong} in at least two experiments")
        figures["strong_latents"] = figure

        # rows without tiles (probe labels) keep blank bucket cells and only get scatters against their target
        debug = self.results["debug"]
        num_buckets = self._cfg["perturbations"]["coverage"]["buckets"]
        figure = Figure(figsize=(2.4 * num_buckets + 6, 2.6 * len(labelling_results)))
        axes = figure.subplots(len(labelling_results), num_buckets + 3, squeeze=False, gridspec_kw={"width_ratios": [1] * num_buckets + [0.3, 1, 1]})
        for row, (name, experiment) in zip(axes, labelling_results.items()):
            entries = debug.get(name, [None] * num_buckets)
            for axis, entry in zip(row, entries):
                if entry is None:  # bucket left empty by the try limit, or a row without tiles
                    axis.axis("off")
                    continue
                axis.imshow(entry["tile"].permute(1, 2, 0).numpy())  # (H, W, 3)
                axis.set_title(f"{name} {entry['intensity']:.3f}", fontsize=9)
                axis.axis("off")
            row[-3].axis("off")
            # the latents are sorted by absolute correlation, so index 0 is the top latent and index -1 the K-th
            x = experiment["target"].numpy()  # the intensity of each tile, or the probe value of each validation tile
            for axis, rank, title in ((row[-2], 0, "top 1"), (row[-1], -1, f"top {self._cfg['top_k']}")):
                latent = experiment["top_latents"][rank]
                r = experiment["top_latent_correlations"][rank]
                y = experiment["embeddings"][:, latent].numpy()
                axis.scatter(x, y, s=4, color="tab:blue", alpha=0.4)
                slope, intercept = np.polyfit(x, y, 1)  # least-squares line through the tiles
                axis.plot([x.min(), x.max()], [slope * x.min() + intercept, slope * x.max() + intercept], color="tab:orange")
                axis.text(0.03, 0.97, f"{title}: latent {latent}\nr {r:+.2f}", transform=axis.transAxes, va="top", fontsize=8)  # inside the axes so it cannot spill into neighbours
        figure.suptitle(f"{layer_name}: perturbed validation tiles per intensity bucket, and scatters of the top and K-th latents per type and probe label")
        figures["debug_perturbations"] = figure
        return figures
