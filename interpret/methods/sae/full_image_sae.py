# interpret/methods/sae/full_image_sae.py: the full image SAE method for one dataset, a thin experiment.
# DEPRECATED: uses only the validation split (no test split yet), switching it to test is a future TODO

from pathlib import Path
import torch
from matplotlib.figure import Figure
from interpret.methods.sae.sae_utils import label_concepts, split_tiles, top_labels, train_sae
from interpret.utils import strided_indices


# The SAE method of one dataset: trains the SAE, names its latents on the validation tiles, and shows example validation tiles
class FullImageSAE:
    # the inputs: the activations of each kept layer, the seed, this method's config, and this dataset's name and folders
    def __init__(self, activation_datasets, seed, method_cfg, dataset, results_dir, wandb_dir):
        self._activation_datasets = activation_datasets  # {layer name: ActivationDataset}, one per kept layer
        self._seed = seed  # only for the fold splitter (the seeding policy is in main() of interpret.py)
        # the labels and the stratification field of this dataset, picked from their per-dataset entries
        self._cfg = {**method_cfg, "labels": method_cfg["labels"][dataset], "train": {**method_cfg["train"], "stratify": method_cfg["train"]["stratify"][dataset]}}
        self._dataset = dataset  # the dataset's name, for the W&B run
        self._results_dir = Path(results_dir)  # this run's folder, where train_sae saves the SAE weights
        self._wandb_dir = Path(wandb_dir)  # W&B files go under /data, not the repo (see AGENTS.md)
        self.results = None  # set by run(), the results contract is in main() of interpret.py

    # the SAE training (with its split), the labeling of the latents on the validation tiles, then the results
    def run(self):
        layer_name = list(self._activation_datasets.keys())[self._cfg["layer"]]  # the layer, by index into the kept layers in forward order
        activation_dataset = self._activation_datasets[layer_name]

        # STEP 1: train the SAE on the training tiles of its split
        tiles = activation_dataset.get_block("activations", "cls")
        all_labels = activation_dataset.get_block("labels", to_device=False)  # {field: (N,)} on the CPU (not needed on GPU as SAE training is self-supervised)
        run_name = f"full_image_sae-{self._dataset}-{layer_name}"
        weights_save_path = self._results_dir / "full_image_sae_weights.pt"
        train_indices, val_indices, _ = split_tiles(all_labels, self._cfg["train"], self._seed)
        sae = train_sae(tiles, train_indices, val_indices, self._cfg["train"], self._cfg["model"], run_name, self._wandb_dir, weights_save_path)

        # STEP 2: name the latents on the validation tiles, which the SAE was not fit on
        with torch.inference_mode():
            val_sae_embeddings = sae.encode(tiles[val_indices]).cpu()  # (N_val, dict_size)
        targets = torch.stack([all_labels[field][val_indices] for field in self._cfg["labels"]], dim=1)  # (N_val, T)
        channel_labeling = label_concepts(val_sae_embeddings, targets, self._cfg["labels"])

        # STEP 3: example tiles evenly spaced over the validation tiles, taken from their SAE embeddings already computed in STEP 2
        example_positions = strided_indices(len(val_indices), self._cfg["plot"]["num_examples"])
        example_indices = val_indices[example_positions].tolist()
        example_sae_embeddings = val_sae_embeddings[example_positions]  # (num_examples, dict_size)
        examples = []
        for index, sae_embedding in zip(example_indices, example_sae_embeddings):
            tile_labels = top_labels(sae_embedding, channel_labeling, self._cfg["plot"]["num_latents"])
            examples.append({"image": activation_dataset[index]["image"], "labels": tile_labels})

        self.results = {"layer_name": layer_name, **channel_labeling, "examples": examples}

    # the example tiles with their top labels (the training curves are in W&B, not repeated here)
    def plot(self):
        layer_name = self.results["layer_name"]
        figures = {}

        figure = Figure(figsize=(8, 3 * len(self.results["examples"])))
        # one row per example tile: the image on the left, its top labels as text on the right
        axes = figure.subplots(len(self.results["examples"]), 2, squeeze=False, gridspec_kw={"width_ratios": [1, 2]})
        for (image_axis, text_axis), example in zip(axes, self.results["examples"]):
            image_axis.imshow(example["image"].permute(1, 2, 0).numpy())  # (H, W, 3)
            image_axis.axis("off")
            lines = []
            for entry in example["labels"]:
                lines.append(f"latent {entry['latent_index']} ({entry['activation']:.2f})")
                for label, correlation in entry["labels"]:
                    lines.append(f"  {label}: r={correlation:.2f}")
            text_axis.text(0, 0.5, "\n".join(lines), va="center", fontsize=8)
            text_axis.axis("off")
        figure.suptitle(f"SAE on {layer_name}: example validation tiles with their top labels")
        figures["examples_sae"] = figure
        return figures
