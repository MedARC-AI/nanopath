# interpret/dashboard.py: builds the self-contained dashboard.html of a run from its results.pt, its plots and README.md.
# write_dashboard is the entry point. For RELAX and attention_map, the maps are layers over the input, each with an opacity slider, and a slider per card sets all of them.

import base64
import html
import io
import json
import re
from pathlib import Path

import markdown
import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image


def encode_image_base64(image_or_bytes, format="PNG"):
    if isinstance(image_or_bytes, (bytes, bytearray)):
        return base64.b64encode(image_or_bytes).decode()
    buffer = io.BytesIO()
    image_or_bytes.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode()

# Style of the dashboard: the browser's own light/dark colors, a readable column, plots side by side.
STYLE = """
:root { color-scheme: light dark; }
body { font-family: system-ui, sans-serif; max-width: 1400px; margin: 2rem auto; padding: 0 1rem; line-height: 1.55; }
h1 { margin-bottom: 1rem; }
h2 { margin: 0 0 1rem; padding-bottom: .5rem; border-bottom: 2px solid #8886; font-size: 1.5rem; }
table { border-collapse: collapse; }
th, td { border: 1px solid #8884; padding: .3rem .6rem; text-align: left; vertical-align: top; }
tr:nth-child(even) td { background: #8881; }
.card { background: #8881; border: 1px solid #8883; border-radius: 12px; padding: 1.2rem 1.5rem; margin: 2.5rem 0; box-shadow: 0 2px 8px #0002; }
details { border: 1px solid #8884; border-radius: 8px; padding: .4rem .8rem; margin: .6rem 0; overflow-x: auto; }
details[open] { background: #8881; }
summary { cursor: pointer; font-weight: 600; }
summary:hover { opacity: .7; }
.card > summary h2 { margin: 0; border: 0; font-size: 1.3rem; }
.card[open] > summary { margin-bottom: 1rem; }
.plots { display: flex; flex-wrap: wrap; gap: 1rem; margin-bottom: 1rem; }
.plots img { max-width: 100%; height: auto; background: white; border-radius: 8px; box-shadow: 0 1px 4px #0003; }
.two-col-header { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-bottom: 0.5rem; font-weight: 700; font-size: 1.1rem; text-align: center; }
.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; align-items: start; }
.col { display: flex; flex-direction: column; gap: 1rem; min-width: 0; }
pre { overflow-x: auto; }
.layer-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.75rem; width: 100%; margin-bottom: 2rem; }
.panel { display: flex; flex-direction: column; gap: .3rem; min-width: 0; font-size: .85rem; }
.panel b, .panel > span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }  /* one line each, so every row has the same height and groups stay aligned */
.layers { width: 100%; background-size: 100% 100%; }
.layers img { display: block; width: 100%; image-rendering: pixelated; }
.scale { display: inline-block; width: 6rem; height: .7rem; border-radius: 3px; }
[id] { scroll-margin-top: 4rem; }
#zoom { display: none; position: fixed; inset: 0; z-index: 10; place-items: center; background: #000d; cursor: zoom-out; }
#zoom.open { display: grid; }
#zoom img { max-width: 90vw; max-height: 90vh; }
#zoom .layers { width: min(90vw, 90vh); }
[hidden] { display: none !important; }
.bar { position: sticky; top: 0; z-index: 5; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: .5rem; padding: .5rem 0; background: Canvas; }
.tab { font: inherit; border: 1px solid #8884; border-radius: 8px; background: #8881; padding: .3rem .8rem; margin-right: .3rem; cursor: pointer; }
.tab.active { background: #8884; font-weight: 700; }
.bar label { margin-left: 1rem; cursor: pointer; }
"""

# Page script: zooms any image on click (a layer stack with its input underneath).
ZOOM_SCRIPT = """
const zoom = document.getElementById('zoom');
document.addEventListener('keydown', e => { if (e.key === 'Escape') zoom.classList.remove('open'); });
document.addEventListener('click', e => {
  if (e.target.closest('#zoom')) return zoom.classList.remove('open');
  if (e.target.tagName !== 'IMG') return;
  const target = e.target.parentElement.classList.contains('layers') ? e.target.parentElement : e.target;
  zoom.replaceChildren(target.cloneNode(true));
  zoom.classList.add('open');
});
"""

# Tabs and toggle: the toggle picks the tab row (datasets or methods), a tab picks the cards to show, and the cards of the other tabs stay hidden.
TABS_SCRIPT = """
const render = () => {
  const group = document.querySelector("input[name='group']:checked").value;
  document.querySelectorAll('.tab').forEach(t => t.hidden = t.dataset.group !== group);
  const tab = document.querySelector(`.tab[data-group='${group}'].active`) || document.querySelector(`.tab[data-group='${group}']`);
  document.querySelectorAll('.card').forEach(c => c.hidden = c.dataset[group] !== tab.dataset.key);
};
document.querySelectorAll('.tab').forEach(t => t.onclick = () => {
  document.querySelectorAll(`.tab[data-group='${t.dataset.group}']`).forEach(o => o.classList.toggle('active', o === t));
  render();
});
document.querySelectorAll("input[name='group']").forEach(r => r.onchange = render);
render();
"""


# One panel per layer: the input (embedded once per row as a CSS background) with the layer over it at half opacity, and a slider that sets the layer's opacity.
# A layer is a (id, name, PNG, colour scale text) tuple; the colour scale is the CSS gradient of its colormap.
def layer_row_html(row_id, image_jpeg, layers, gradient):
    style = f"<style>.{row_id} {{ background-image: url(data:image/jpeg;base64,{image_jpeg}); }}</style>"
    panels = ""
    for layer_id, name, layer_png, scale_text in layers:
        overlay = f"<img id='{layer_id}' src='data:image/png;base64,{layer_png}' alt='{name}' style='opacity: 0.5'>"
        slider = f"<input class='layer-slider' type='range' min='0' max='100' value='50' oninput=\"document.getElementById('{layer_id}').style.opacity = this.value / 100\">"
        scale = f"<span><span class='scale' style='background: {gradient}'></span> {scale_text}</span>"
        panels += f"<div class='panel'><div class='layers {row_id}'>{overlay}</div><b>{name}</b>{slider}{scale}</div>"
    return f"{style}<div class='layer-row'>{panels}</div>"


def colormap_gradient(name):
    stops = [colormaps[name](position) for position in (0.0, 0.25, 0.5, 0.75, 1.0)]
    return f"linear-gradient(to right, {', '.join(f'rgb({round(r * 255)}, {round(g * 255)}, {round(b * 255)})' for r, g, b, _ in stops)})"


# The RELAX maps for the dashboard, built from its results (not from its static figures): one row per image with three layers, the importance, the uncertainty and the thresholded
# importance, each as a coolwarm heat map (cold = low, warm = high) with its own colour scale and value range; the uncertain pixels of the thresholded map are transparent.
def relax_layers_html(relax_results, prefix="relax"):
    colormap = colormaps["coolwarm"]
    page_part = ""
    for image_index in relax_results["image_indices"]:
        maps = relax_results["maps"][image_index]
        image_channels_last = maps["image"].permute(1, 2, 0).numpy()  # (H, W, 3) in [0, 1]
        image_jpeg = encode_image_base64(Image.fromarray((image_channels_last * 255).round().astype(np.uint8)), format="JPEG")
        layers = []
        for map_name in ("importance", "uncertainty", "thresholded_importance"):
            values = maps[map_name].numpy()  # (H, W)
            is_shown = np.ones_like(values, dtype=bool)  # (H, W), the pixels that are coloured
            if map_name == "thresholded_importance":
                is_shown = values != 0  # the uncertain pixels (set to 0) are not coloured
            low = values[is_shown].min()
            high = values[is_shown].max()
            scaled = (values - low) / (high - low)  # [0, 1] over the shown range of this map
            rgba = colormap(scaled)  # (H, W, 4) in [0, 1]
            rgba[:, :, 3] = is_shown  # transparent where not shown
            layer_png = encode_image_base64(Image.fromarray((rgba * 255).round().astype(np.uint8)))
            layers.append((f"{prefix}_{image_index}_{map_name}", f"image {image_index}: {map_name.replace('_', ' ')}", layer_png, f"{low:.3g} to {high:.3g}"))
        page_part += layer_row_html(f"{prefix}_{image_index}", image_jpeg, layers, colormap_gradient("coolwarm"))
    return page_part


# The attention maps for the dashboard, one row per tile with one layer per head of the last block: the CLS-to-patch attention on the patch grid, which the browser
# stretches over the tile with pixelated rendering (each patch stays a square), with one colour scale shared by the heads of a tile.
def attention_layers_html(attention_results, prefix="attention"):
    colormap = colormaps["Blues"]
    page_part = ""
    for tile_index in attention_results["tile_indices"]:
        tile = attention_results["tiles"][tile_index]
        image = tile["rgb"].permute(1, 2, 0).numpy()  # (H, W, 3) in [0, 1]
        image_jpeg = encode_image_base64(Image.fromarray((image * 255).round().astype(np.uint8)), format="JPEG")
        heads, num_patches = tile["attn"].shape
        grid = tile["attn"].reshape(heads, int(num_patches ** 0.5), -1).numpy()  # (heads, g, g)
        low, high = grid.min(), grid.max()
        normalized = (grid - low) / (high - low)  # [0, 1] shared by the heads of this tile
        layers = []
        for head, values in enumerate(normalized):
            layer_png = encode_image_base64(Image.fromarray((colormap(values) * 255).round().astype(np.uint8)))
            layers.append((f"{prefix}_{tile_index}_head_{head}", f"tile {tile_index}: head {head}", layer_png, f"{low:.3g} to {high:.3g}"))
        page_part += layer_row_html(f"{prefix}_{tile_index}", image_jpeg, layers, colormap_gradient("Blues"))
    return page_part


def _render_method_plots(results_dir, method_name, results=None, prefix="plot"):
    headline_plots, debug_plots = "", ""
    method_dir = results_dir / method_name
    if method_dir.exists():
        for plot_path in sorted(method_dir.glob("*.png"), key=lambda path: (path.name.startswith("debug_baseline_"), path.name)):  # baseline maps last, below the histograms
            encoded = encode_image_base64(plot_path.read_bytes())
            img = f"<img src='data:image/png;base64,{encoded}' alt='{plot_path.stem}'>"
            if plot_path.name.startswith("debug_"):
                debug_plots += img
            else:
                headline_plots += img
    if method_name == "relax" and results and "relax" in results:
        headline_plots = relax_layers_html(results["relax"], prefix=prefix)
    if method_name == "attention_map" and results and "attention_map" in results:
        headline_plots = attention_layers_html(results["attention_map"], prefix=prefix)
    return headline_plots, debug_plots


# Writes results_dir/dashboard.html, to open with a double click: the settings of the run, then one collapsed-by-default card per dataset and method with its plots (embedded in the file,
# so it can be moved or sent around) and the questions and papers of that method's subsection of README.md as toggles (its notes on the paper(s) are private and left out of the dashboard).
# The tab bar and toggle (TABS_SCRIPT) show the cards of one dataset or one method at a time. dataset_dirs maps each dataset to its (trained, baseline) folders, baseline None without one.
# A method the baseline did not run (e.g. the SAE) gets a single column of trained plots.
def write_dashboard(results_dir, cfg, dataset_dirs):
    icfg = cfg["interpret"]
    readme = (Path(__file__).resolve().parent / "README.md").read_text()

    summary = {"checkpoint": icfg["checkpoint_path"]}
    if icfg["baseline_checkpoint_path"]:
        summary["baseline"] = icfg["baseline_checkpoint_path"]
    summary |= {"checkpoint weights": icfg["model_weights"], "datasets": ", ".join(dataset_dirs), "methods": ", ".join(icfg["methods"])}

    summary_rows = "".join(f"<tr><th>{k}</th><td>{html.escape(str(v))}</td></tr>" for k, v in summary.items())
    body = f"<h1>interpretability run</h1><table>{summary_rows}</table>"
    body += f"<details><summary>full config</summary><pre>{html.escape(json.dumps(cfg, indent=2))}</pre></details>"

    # Tab bar: a tab per dataset and per method, and the toggle on its right picks which row of tabs is shown.
    tabs = "".join(f"<button class='tab' data-group='dataset' data-key='{name}'>{name}</button>" for name in dataset_dirs)
    tabs += "".join(f"<button class='tab' data-group='method' data-key='{method_name}'>{method_name}</button>" for method_name in icfg["methods"])
    toggle = "<label><input type='radio' name='group' value='dataset' checked> group by dataset</label><label><input type='radio' name='group' value='method'> group by method</label>"
    bar = f"<div class='bar'><nav>{tabs}</nav><div>{toggle}</div></div>"

    for dataset_name, (trained_dir, baseline_dir) in dataset_dirs.items():
        is_comparison = baseline_dir is not None
        trained_res = torch.load(trained_dir / "results.pt", weights_only=False)
        if is_comparison:
            baseline_res = torch.load(baseline_dir / "results.pt", weights_only=False)

        for method_name in icfg["methods"]:
            card_id = f"{dataset_name}_{method_name}"
            if is_comparison and method_name in baseline_res:
                b_head, b_debug = _render_method_plots(baseline_dir, method_name, baseline_res, prefix=f"{card_id}_b")
                t_head, t_debug = _render_method_plots(trained_dir, method_name, trained_res, prefix=f"{card_id}_t")

                plots_html = f"""
                <div class='two-col-header'><div>Untrained Baseline</div><div>Trained Model</div></div>
                <div class='two-col'>
                    <div class='col'>{b_head}</div>
                    <div class='col'>{t_head}</div>
                </div>
                """
                debug_html = ""
                if b_debug or t_debug:
                    debug_html = f"""
                    <details><summary>debug plots</summary>
                    <div class='two-col'>
                        <div class='col'>{b_debug}</div>
                        <div class='col'>{t_debug}</div>
                    </div></details>
                    """
            else:
                head, debug = _render_method_plots(trained_dir, method_name, trained_res, prefix=card_id)
                plots_html = f"<div class='plots'>{head}</div>"
                debug_html = f"<details><summary>debug plots</summary><div class='plots'>{debug}</div></details>" if debug else ""

            # Sets every layer slider in this card (and so every layer) to the same opacity.
            all_sliders = "<label>opacity of all layers in this card: <input type='range' min='0' max='100' value='50' oninput=\"this.closest('.card').querySelectorAll('.layer-slider').forEach(s => { s.value = this.value; s.dispatchEvent(new Event('input')); })\"></label>" if method_name in ("relax", "attention_map") else ""
            body += f"<details class='card' id='{card_id}' data-dataset='{dataset_name}' data-method='{method_name}'><summary><h2>{dataset_name}: {method_name}</h2></summary>{all_sliders}{plots_html}{debug_html}"

            method_text_match = re.search(rf"^### {method_name}\n(.*?)(?=^##|\Z)", readme, re.S | re.M)
            if method_text_match:
                method_text = method_text_match.group(1)
                for part in re.split(r"(?mi)^(?=papers|questions?|notes on the paper)", method_text):
                    if part.strip() and not part.strip().lower().startswith("notes on the paper"):
                        title, _, part_body = part.partition(":")
                        body += f"<details><summary>{title}</summary>{markdown.markdown(part_body, extensions=['tables'])}</details>"
            body += "</details>"

    page = f"<!doctype html><html><head><meta charset='utf-8'><title>Interpretability run</title><style>{STYLE}</style></head><body>{bar}{body}<div id='zoom'></div><script>{ZOOM_SCRIPT}{TABS_SCRIPT}</script></body></html>"
    (results_dir / "dashboard.html").write_text(page)