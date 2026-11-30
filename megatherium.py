#!/usr/bin/env python3
"""Megatherium's native GTK4 desktop shell for local model workflows."""

from __future__ import annotations

import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import gi

from checkpoint_download import download_repository as download_checkpoint_repository
from dataset_import import (
    PDF_EXTENSIONS,
    TABLE_EXTENSIONS,
    TEXT_EXTENSIONS,
    inspect_dataset,
    prepare_dataset,
)
from model_catalog import search_hf_models
from ollama_client import chat_stream as ollama_chat_stream
from ollama_client import list_models as ollama_list_models
from ollama_client import list_running_models as ollama_list_running_models
from recipe_import import import_recipe

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
from gi.repository import Gdk, Gio, GLib, Gtk, Pango  # noqa: E402

APP_ID = "dev.megatherium.Workbench"
CONFIG_DIR = Path.home() / ".config" / "megatherium"
MODEL_DIR = Path.home() / ".cache" / "megatherium" / "models"
DATASET_DIR = Path.home() / ".local" / "share" / "megatherium" / "datasets"
ICON_DIR = Path(__file__).resolve().parent / "assets" / "icons"
QUANT_TOOL_DIR = Path(os.environ.get("MEGATHERIUM_LLAMA_CPP_DIR", Path.home() / ".local" / "share" / "megatherium" / "tools" / "llama.cpp"))

CSS = """
* { font-family: Sans; }
window { background: #d8c39a; color: #252b26; }
.sidebar { background: #202923; color: #e6ebe4; padding: 18px 12px; }
.brand { font-size: 17px; font-weight: 700; color: #f1f3ed; padding: 5px 4px 18px; }
.soil-scroll { background-color: #d8c39a; }
.soil-scroll viewport { background-color: transparent; }
.nav-caption { color: #849087; font-size: 10px; font-weight: 700; letter-spacing: 1px; padding: 4px 10px 8px; }
.nav-button { background: transparent; color: #aeb8ae; border-radius: 7px; padding: 9px 10px; margin: 2px 0; }
.nav-button:hover { background: #2c3830; color: #f1f4ed; }
.nav-button.active { background: #35453a; color: #d5e8d1; }
.sidebar-foot { color: #99a59b; font-size: 11px; padding: 12px 9px 4px; }
.topbar { background: #fafbf8; border-bottom: 1px solid #e5e8e1; padding: 10px 26px; }
.crumb { color: #8b948a; font-size: 11px; }
.local-label { color: #718572; font-size: 10px; font-weight: 700; letter-spacing: .8px; }
.content { padding: 25px 28px 20px; }
.content { background-color: transparent; }
.eyebrow { color: #536353; font-size: 10px; font-weight: 700; letter-spacing: 1px; }
.page-title { color: #252d27; font-size: 25px; font-weight: 700; }
.page-subtitle { color: #3f4b40; font-size: 12px; }
.card { background: #fff; border: 1px solid #e5e8e1; border-radius: 10px; padding: 16px; }
.card-title { color: #3a443b; font-size: 13px; font-weight: 700; }
.metric-label { color: #858e83; font-size: 10px; font-weight: 700; letter-spacing: .6px; }
.metric-value { color: #303a32; font-size: 19px; font-weight: 700; }
.metric-foot { color: #939b91; font-size: 10px; }
.muted { color: #626d62; font-size: 11px; }
.primary { background: #314436; color: #f6f8f4; border-radius: 7px; padding: 8px 13px; font-weight: 600; }
.primary:hover { background: #415a47; }
.secondary { background: #fff; color: #526151; border: 1px solid #dfe5dc; border-radius: 7px; padding: 7px 12px; }
.secondary:hover { background: #f5f8f3; }
.row-line { border-bottom: 1px solid #edf0ea; padding: 10px 3px; }
.tag { background: #eef3eb; color: #688067; border-radius: 5px; padding: 4px 7px; font-size: 9px; font-weight: 700; }
.warning { background: #f7f4e9; border: 1px solid #eee8d3; border-radius: 8px; padding: 12px; color: #827749; font-size: 11px; }
entry, entry text, spinbutton, spinbutton text { color: #252b26; caret-color: #252b26; }
entry { background: #fff; border: 1px solid #dfe4dc; border-radius: 6px; padding: 7px; }
entry:focus { border-color: #718672; }
entry placeholder { color: #747f75; }
dropdown, spinbutton { background: #fff; border: 1px solid #dfe4dc; border-radius: 6px; padding: 7px; }
textview, textview text { color: #252b26; caret-color: #252b26; }
textview { background: #fafbf8; border: 1px solid #e5e8e1; border-radius: 7px; padding: 8px; }
separator { background: #e7eae4; }
"""


def detect_hardware() -> dict[str, str]:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[-1].strip()
                break
    except OSError:
        pass
    cpu = f"{cpu} · {os.cpu_count() or 1} logical CPUs"
    try:
        mem_kb = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal:")))
        memory = f"{mem_kb / 1024 / 1024:.1f} GB"
    except (OSError, StopIteration, ValueError):
        memory = "Unknown"

    gpu = "No ROCm GPU agent detected"
    rocm_status = "ROCm tools not found"
    rocminfo = shutil.which("rocminfo")
    if rocminfo:
        try:
            result = subprocess.run([rocminfo], capture_output=True, text=True, timeout=4, check=False)
            agents = re.findall(r"\bName:\s*(gfx[0-9a-f]+)", result.stdout, re.I)
            if agents:
                gpu = ", ".join(sorted(set(agents)))
                rocm_status = "Runtime reports agent(s)"
            elif result.returncode == 0:
                rocm_status = "ROCm present; no GPU agent reported"
            else:
                rocm_status = "ROCm probe returned an error"
        except (OSError, subprocess.TimeoutExpired):
            rocm_status = "ROCm probe timed out or failed"
    elif shutil.which("rocm-smi"):
        gpu = "ROCm SMI available; run rocminfo for agent details"
        rocm_status = "ROCm management tool found"

    return {"cpu": cpu, "memory": memory, "gpu": gpu, "rocm": rocm_status}


class Megatherium(Gtk.Application):
    def __init__(self) -> None:
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.DEFAULT_FLAGS)
        self.window: Gtk.ApplicationWindow | None = None
        self.stack: Gtk.Stack | None = None
        self.nav_buttons: dict[str, Gtk.Button] = {}
        self.hardware = {"cpu": "Not probed", "memory": "Not probed", "gpu": "Not probed", "rocm": "Probe the local runtime"}
        self.model_list: Gtk.Box | None = None
        self.ollama_endpoint: Gtk.Entry | None = None
        self.ollama_status: Gtk.Label | None = None
        self.ollama_model_list: Gtk.Box | None = None
        self.ollama_model_dropdown: Gtk.DropDown | None = None
        self.ollama_model_names: list[str] = []
        self.ollama_prompt: Gtk.Entry | None = None
        self.ollama_reply: Gtk.TextView | None = None
        self.ollama_sync_button: Gtk.Button | None = None
        self.model_compatibility_note: Gtk.Label | None = None
        self.base_model_options: dict[str, tuple[str, str]] = {}
        self.ollama_request_active = False
        self.ollama_last_refresh = 0.0
        self.recipe_preview: Gtk.TextView | None = None
        self.recipe_save_button: Gtk.Button | None = None
        self.recipe_apply_button: Gtk.Button | None = None
        self.imported_recipe: dict[str, object] | None = None
        self.training_controls: dict[str, Gtk.Widget] = {}
        self.dataset_entry: Gtk.Entry | None = None
        self.dataset_file_status: Gtk.Label | None = None
        self.dataset_preview: Gtk.TextView | None = None
        self.dataset_inspected_path: str | None = None
        self.dataset_inspection: dict[str, object] | None = None
        self.training_python_entry: Gtk.Entry | None = None
        self.training_log: Gtk.TextView | None = None
        self.training_start_button: Gtk.Button | None = None
        self.training_stop_button: Gtk.Button | None = None
        self.training_process: subprocess.Popen[str] | None = None
        self.training_launch_after_prepare = False
        self.quant_source_dropdown: Gtk.DropDown | None = None
        self.quant_source_options: dict[str, Path] = {}
        self.quant_output_entry: Gtk.Entry | None = None
        self.quant_format_dropdown: Gtk.DropDown | None = None
        self.quant_status: Gtk.Label | None = None
        self.quant_log: Gtk.TextView | None = None
        self.quant_start_button: Gtk.Button | None = None
        self.quant_stop_button: Gtk.Button | None = None
        self.quant_threads: Gtk.SpinButton | None = None
        self.quant_process: subprocess.Popen[str] | None = None
        self.quant_output_user_edited = False
        self.quant_updating_output = False
        self.csv_headers_path: str | None = None
        self.csv_mapping_box: Gtk.Box | None = None
        self.csv_mode: Gtk.DropDown | None = None
        self.csv_columns: list[Gtk.DropDown] = []
        self.dataset_mapping: dict[str, str | None] | None = None
        self.model_dropdown: Gtk.DropDown | None = None
        self.hf_repo_entry: Gtk.Entry | None = None
        self.hf_search_entry: Gtk.Entry | None = None
        self.hf_search_button: Gtk.Button | None = None
        self.hf_search_results: Gtk.DropDown | None = None
        self.hf_search_status: Gtk.Label | None = None
        self.hf_search_options: dict[str, dict[str, object]] = {}
        self.checkpoint_download_status: Gtk.Label | None = None
        self.checkpoint_download_button: Gtk.Button | None = None
        self.system_cards: dict[str, Gtk.Box] = {}
        self.metric_values: list[Gtk.Box] = []
        self.responsive_grids: list[tuple[Gtk.Grid, list[tuple[Gtk.Widget, int, int, int, int]], list[tuple[Gtk.Widget, int, int, int, int]]]] = []
        self.responsive_is_narrow: bool | None = None

    def do_activate(self) -> None:
        if self.window:
            self.window.present()
            return
        provider = Gtk.CssProvider()
        provider.load_from_data(CSS.encode())
        display = Gdk.Display.get_default()
        if display:
            Gtk.StyleContext.add_provider_for_display(display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        self.window = Gtk.ApplicationWindow(application=self, title="Megatherium")
        self.window.set_default_size(1200, 790)
        self.window.set_size_request(880, 620)
        outer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        self.window.set_child(outer)
        outer.append(self._sidebar())

        main = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        main.set_hexpand(True)
        outer.append(main)
        main.append(self._topbar())
        self.stack = Gtk.Stack(transition_type=Gtk.StackTransitionType.CROSSFADE, transition_duration=130)
        self.stack.set_vexpand(True)
        for name, page in (("Overview", self._overview()), ("Models", self._models_page()), ("Training", self._training_page()), ("Quantization", self._quantization_page()), ("System", self._system_page())):
            self.stack.add_named(self._scroll(page), name)
        main.append(self.stack)
        self.window.present()
        GLib.timeout_add(300, self._refresh_responsive_layout)
        GLib.timeout_add_seconds(30, self._auto_sync_ollama)
        self._refresh_ollama_models()

    def _register_responsive_grid(
        self,
        grid: Gtk.Grid,
        wide: list[tuple[Gtk.Widget, int, int, int, int]],
        narrow: list[tuple[Gtk.Widget, int, int, int, int]],
    ) -> None:
        self.responsive_grids.append((grid, wide, narrow))

    def _refresh_responsive_layout(self) -> bool:
        if not self.window:
            return GLib.SOURCE_REMOVE
        narrow = self.window.get_width() < 1180
        if narrow == self.responsive_is_narrow:
            return GLib.SOURCE_CONTINUE
        self.responsive_is_narrow = narrow
        for grid, wide, compact in self.responsive_grids:
            children = {placement[0] for placement in wide}
            for child in children:
                grid.remove(child)
            for child, column, row, width, height in (compact if narrow else wide):
                grid.attach(child, column, row, width, height)
        return GLib.SOURCE_CONTINUE

    def _sidebar(self) -> Gtk.Widget:
        side = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        side.add_css_class("sidebar")
        side.set_size_request(208, -1)
        brand = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        mark = Gtk.Image.new_from_file(str(ICON_DIR / "sloth-skull.png"))
        mark.set_pixel_size(42)
        mark.set_tooltip_text("Pixel sloth skull")
        brand.append(mark)
        word = Gtk.Label(label="megatherium")
        word.add_css_class("brand")
        brand.append(word)
        side.append(brand)
        caption = Gtk.Label(label="WORKSPACE", xalign=0)
        caption.add_css_class("nav-caption")
        side.append(caption)
        for label, icon_name in (("Overview", "footprint.png"), ("Models", "ribcage.png"), ("Training", "long-bone.png"), ("Quantization", "tooth.png"), ("System", "vertebra.png")):
            button = Gtk.Button()
            button_content = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=9)
            button_icon = Gtk.Image.new_from_file(str(ICON_DIR / icon_name))
            button_icon.set_pixel_size(24)
            button_icon.add_css_class("nav-icon")
            button_content.append(button_icon)
            button_label = Gtk.Label(label=label, xalign=0)
            button_label.set_hexpand(True)
            button_content.append(button_label)
            button.set_child(button_content)
            button.add_css_class("nav-button")
            if label == "Overview":
                button.add_css_class("active")
            button.set_halign(Gtk.Align.FILL)
            button.connect("clicked", self._navigate, label)
            side.append(button)
            self.nav_buttons[label] = button
        spacer = Gtk.Box()
        spacer.set_vexpand(True)
        side.append(spacer)
        separator = Gtk.Separator()
        side.append(separator)
        foot = Gtk.Label(label="LOCAL WORKSPACE\nNo cloud accounts connected", xalign=0)
        foot.add_css_class("sidebar-foot")
        side.append(foot)
        return side

    def _topbar(self) -> Gtk.Widget:
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        bar.add_css_class("topbar")
        crumb = Gtk.Label(label="Workspace   /   Overview", xalign=0)
        crumb.add_css_class("crumb")
        bar.append(crumb)
        fill = Gtk.Box()
        fill.set_hexpand(True)
        bar.append(fill)
        local = Gtk.Label(label="●  LOCAL ONLY")
        local.add_css_class("local-label")
        bar.append(local)
        return bar

    def _scroll(self, child: Gtk.Widget) -> Gtk.Widget:
        scroll = Gtk.ScrolledWindow()
        scroll.add_css_class("soil-scroll")
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_child(child)
        return scroll

    def _page(self, eyebrow: str, title: str, subtitle: str) -> Gtk.Box:
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=15)
        page.add_css_class("content")
        label = Gtk.Label(label=eyebrow.upper(), xalign=0)
        label.add_css_class("eyebrow")
        page.append(label)
        title_label = Gtk.Label(label=title, xalign=0)
        title_label.add_css_class("page-title")
        page.append(title_label)
        sub = Gtk.Label(label=subtitle, xalign=0)
        sub.add_css_class("page-subtitle")
        page.append(sub)
        return page

    def _card(self, title: str | None = None) -> Gtk.Box:
        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        card.add_css_class("card")
        if title:
            heading = Gtk.Label(label=title, xalign=0)
            heading.add_css_class("card-title")
            card.append(heading)
        return card

    def _metric(self, label: str, value: str, foot: str) -> Gtk.Box:
        card = self._card()
        top = Gtk.Label(label=label.upper(), xalign=0)
        top.add_css_class("metric-label")
        card.append(top)
        val = Gtk.Label(label=value, xalign=0)
        val.add_css_class("metric-value")
        card.append(val)
        sub = Gtk.Label(label=foot, xalign=0)
        sub.add_css_class("metric-foot")
        card.append(sub)
        return card

    def _overview(self) -> Gtk.Widget:
        page = self._page("Friday · local workspace", "Good morning, operator.", "A lean workspace for training and managing local language models.")
        metrics = Gtk.Grid(column_spacing=11, row_spacing=11)
        metrics.set_column_homogeneous(True)
        items = [("Compute device", "Not probed", "Check ROCm and accelerator agents"), ("System memory", "Not probed", "Available RAM will be detected locally"), ("Model library", str(len(self._model_paths())) + " models", "Stored in your local model directory"), ("Active sessions", "0", "No local training backend attached")]
        self.metric_values = []
        for index, (name, value, foot) in enumerate(items):
            metric = self._metric(name, value, foot)
            metrics.attach(metric, index, 0, 1, 1)
            self.metric_values.append(metric)
        page.append(metrics)
        self._register_responsive_grid(
            metrics,
            [(widget, index, 0, 1, 1) for index, widget in enumerate(self.metric_values)],
            [(widget, index % 2, index // 2, 1, 1) for index, widget in enumerate(self.metric_values)],
        )

        columns = Gtk.Grid(column_spacing=12, row_spacing=12)
        columns.set_column_homogeneous(True)
        training = self._card("Training sessions")
        training.set_size_request(-1, 245)
        empty = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=9)
        empty.set_valign(Gtk.Align.CENTER)
        empty.set_halign(Gtk.Align.CENTER)
        glyph = Gtk.Image.new_from_file(str(ICON_DIR / "footprint.png"))
        glyph.set_pixel_size(22)
        glyph.set_margin_top(12)
        empty.append(glyph)
        msg = Gtk.Label(label="No sessions running", xalign=0.5)
        msg.add_css_class("card-title")
        empty.append(msg)
        sub = Gtk.Label(label="Configure an adapter training profile for your local runtime.", xalign=0.5, wrap=True)
        sub.add_css_class("muted")
        empty.append(sub)
        start = Gtk.Button(label="Configure a run")
        start.add_css_class("primary")
        start.set_halign(Gtk.Align.CENTER)
        start.connect("clicked", self._navigate, "Training")
        empty.append(start)
        training.append(empty)
        columns.attach(training, 0, 0, 2, 1)

        quick = self._card("Quick actions")
        for label, detail, target in (("Browse local models", "Inspect model files", "Models"), ("Prepare quantization", "Create a conversion profile", "Quantization"), ("Probe compatibility", "Inspect CPU, memory and ROCm", "System")):
            button = Gtk.Button(label=f"{label}   →\n{detail}")
            button.add_css_class("secondary")
            button.set_halign(Gtk.Align.FILL)
            button.connect("clicked", self._navigate, target)
            quick.append(button)
        columns.attach(quick, 2, 0, 1, 1)
        page.append(columns)
        self._register_responsive_grid(columns, [(training, 0, 0, 2, 1), (quick, 2, 0, 1, 1)], [(training, 0, 0, 1, 1), (quick, 0, 1, 1, 1)])

        note = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=9)
        note.add_css_class("warning")
        note.append(Gtk.Label(label="ⓘ", valign=Gtk.Align.CENTER))
        note.append(Gtk.Label(label="Designed for limited memory and older workstations. Hardware support is reported by the local runtime probe.", xalign=0, wrap=True))
        page.append(note)
        return page

    def _model_paths(self) -> list[Path]:
        if not MODEL_DIR.is_dir():
            return []
        supported = {".gguf", ".safetensors", ".bin", ".pt", ".pth"}
        paths = [p for p in MODEL_DIR.iterdir() if p.is_file() and p.suffix.lower() in supported]
        for folder in MODEL_DIR.iterdir():
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            if not (folder / "config.json").is_file():
                continue
            has_tokenizer = any((folder / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "vocab.json"))
            has_weights = any(folder.glob("*.safetensors")) or any(folder.glob("*.bin"))
            if has_tokenizer and has_weights:
                paths.append(folder)
        return sorted(paths, key=lambda p: p.name.lower())

    def _models_page(self) -> Gtk.Widget:
        page = self._page("Local library", "Your models", f"Local files in {MODEL_DIR} and models already installed in Ollama")
        card = self._card("Available files")
        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        hint = Gtk.Label(label="Model metadata is read from local files only.", xalign=0)
        hint.add_css_class("muted")
        hint.set_hexpand(True)
        actions.append(hint)
        choose = Gtk.Button(label="Choose model folder")
        choose.add_css_class("secondary")
        choose.connect("clicked", self._choose_model_folder)
        actions.append(choose)
        card.append(actions)
        self.model_list = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        card.append(self.model_list)
        self._refresh_model_list()
        page.append(card)

        ollama = self._card("Models installed in Ollama")
        ollama_controls = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        endpoint_label = Gtk.Label(label="Local Ollama address", xalign=0)
        endpoint_label.add_css_class("metric-label")
        ollama.append(endpoint_label)
        self.ollama_endpoint = Gtk.Entry(text="http://127.0.0.1:11434")
        self.ollama_endpoint.set_tooltip_text("Megatherium connects only to Ollama on this computer.")
        self.ollama_endpoint.set_hexpand(True)
        ollama_controls.append(self.ollama_endpoint)
        self.ollama_sync_button = Gtk.Button(label="Connect")
        self.ollama_sync_button.add_css_class("primary")
        self.ollama_sync_button.connect("clicked", self._refresh_ollama_models)
        ollama_controls.append(self.ollama_sync_button)
        ollama.append(ollama_controls)
        self.ollama_status = Gtk.Label(label="Megatherium will find installed models automatically. Model files stay in Ollama.", xalign=0, wrap=True)
        self.ollama_status.add_css_class("muted")
        ollama.append(self.ollama_status)
        self.ollama_model_list = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        ollama.append(self.ollama_model_list)
        self.ollama_model_dropdown = Gtk.DropDown.new_from_strings(["Refresh to discover models"])
        self.ollama_model_dropdown.set_sensitive(False)
        self._field(ollama, "Model for local prompt check", self.ollama_model_dropdown)
        prompt_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.ollama_prompt = Gtk.Entry(placeholder_text="Enter a prompt for the selected model")
        self.ollama_prompt.set_hexpand(True)
        prompt_row.append(self.ollama_prompt)
        send = Gtk.Button(label="Send")
        send.add_css_class("primary")
        send.connect("clicked", self._send_ollama_prompt)
        prompt_row.append(send)
        ollama.append(prompt_row)
        self.ollama_reply = Gtk.TextView(editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.ollama_reply.set_size_request(-1, 110)
        self.ollama_reply.get_buffer().set_text("Responses from Ollama will appear here.")
        ollama.append(self.ollama_reply)
        page.append(ollama)
        return page

    def _refresh_ollama_models(self, _button: Gtk.Button | None = None) -> None:
        if self.ollama_request_active:
            return
        self.ollama_request_active = True
        self.ollama_last_refresh = time.monotonic()
        endpoint = self.ollama_endpoint.get_text().strip() if self.ollama_endpoint else ""
        if self.ollama_sync_button:
            self.ollama_sync_button.set_sensitive(False)
            self.ollama_sync_button.set_label("Connecting…")
        if self.ollama_status:
            self.ollama_status.set_text("Finding installed Ollama models…")

        def work() -> None:
            try:
                models = ollama_list_models(endpoint)
                try:
                    running = ollama_list_running_models(endpoint)
                    result: dict[str, object] = {"endpoint": endpoint, "models": models, "running": running}
                except (OSError, ValueError, RuntimeError) as error:
                    result = {"endpoint": endpoint, "models": models, "running": [], "residency_error": str(error)}
            except (OSError, ValueError, RuntimeError) as error:
                result = {"endpoint": endpoint, "error": str(error)}
            GLib.idle_add(self._ollama_models_ready, result)

        threading.Thread(target=work, daemon=True).start()

    def _auto_sync_ollama(self) -> bool:
        if self.stack and self.stack.get_visible_child_name() == "Models" and not self.ollama_request_active:
            if time.monotonic() - self.ollama_last_refresh >= 30:
                self._refresh_ollama_models()
        return GLib.SOURCE_CONTINUE

    def _ollama_models_ready(self, result: dict[str, object]) -> bool:
        self.ollama_request_active = False
        if "error" in result:
            if self.ollama_status:
                self.ollama_status.set_text(f"Could not connect to Ollama at {result.get('endpoint', 'the selected address')}. {result['error']}")
            if self.ollama_sync_button:
                self.ollama_sync_button.set_label("Retry")
                self.ollama_sync_button.set_sensitive(True)
            return GLib.SOURCE_REMOVE
        models = result["models"]
        running = result["running"]
        running_by_name = {str(model["name"]): model for model in running}
        names = [str(model["name"]) for model in models]
        self.ollama_model_names = names
        self._refresh_base_model_dropdown()
        if self.ollama_model_dropdown:
            self.ollama_model_dropdown.set_model(Gtk.StringList.new(names or ["No installed models found"]))
            self.ollama_model_dropdown.set_sensitive(bool(names))
        if self.ollama_status:
            if names:
                status = f"Connected to {result.get('endpoint', 'local Ollama')}: {len(names)} installed model(s), {len(running_by_name)} currently loaded. New pulls appear automatically."
            else:
                status = f"Connected to {result.get('endpoint', 'local Ollama')}, but it reports no installed models. If you already pulled one, check that this address reaches the same Ollama service and model store."
            if result.get("residency_error"):
                status += " Running-model status is unavailable from this Ollama endpoint."
            status += " Megatherium does not manage model files."
            self.ollama_status.set_text(status)
        if self.ollama_sync_button:
            self.ollama_sync_button.set_label("Sync now")
            self.ollama_sync_button.set_sensitive(True)
        if self.ollama_model_list:
            while child := self.ollama_model_list.get_first_child():
                self.ollama_model_list.remove(child)
            for model in models:
                row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
                row.add_css_class("row-line")
                name = Gtk.Label(label=str(model["name"]), xalign=0)
                name.set_hexpand(True)
                row.append(name)
                size = model.get("size")
                if isinstance(size, (int, float)) and size >= 0:
                    row.append(Gtk.Label(label=f"{size / (1024 ** 3):.1f} GB"))
                details = model.get("details")
                if isinstance(details, dict):
                    quant = details.get("quantization_level")
                    if isinstance(quant, str) and quant:
                        tag = Gtk.Label(label=quant)
                        tag.add_css_class("tag")
                        row.append(tag)
                resident = running_by_name.get(str(model["name"]))
                if resident:
                    vram = resident.get("size_vram")
                    if isinstance(vram, (int, float)) and vram > 0:
                        residency = f"In memory · {vram / (1024 ** 3):.1f} GiB VRAM"
                    else:
                        residency = "In memory · VRAM not reported"
                else:
                    residency = "Installed · not in memory"
                row.append(Gtk.Label(label=residency))
                self.ollama_model_list.append(row)
        return GLib.SOURCE_REMOVE

    def _send_ollama_prompt(self, _button: Gtk.Button) -> None:
        endpoint = self.ollama_endpoint.get_text().strip() if self.ollama_endpoint else ""
        model = self.ollama_model_dropdown.get_selected_item().get_string() if self.ollama_model_dropdown and self.ollama_model_dropdown.get_selected_item() else ""
        prompt = self.ollama_prompt.get_text() if self.ollama_prompt else ""
        if self.ollama_reply:
            self.ollama_reply.get_buffer().set_text("Waiting for the local model…")

        def work() -> None:
            first_fragment = True
            try:
                for fragment in ollama_chat_stream(endpoint, model, prompt):
                    if fragment:
                        if first_fragment:
                            GLib.idle_add(self._replace_ollama_reply, fragment)
                            first_fragment = False
                        else:
                            GLib.idle_add(self._append_ollama_reply, fragment)
            except (OSError, ValueError, RuntimeError) as error:
                message = f"Ollama request failed: {error}"
                if first_fragment:
                    GLib.idle_add(self._replace_ollama_reply, message)
                else:
                    GLib.idle_add(self._append_ollama_reply, f"\n\n{message}")
            else:
                if first_fragment:
                    GLib.idle_add(self._replace_ollama_reply, "The model returned an empty response.")

        threading.Thread(target=work, daemon=True).start()

    def _replace_ollama_reply(self, text: str) -> bool:
        if self.ollama_reply:
            self.ollama_reply.get_buffer().set_text(text)
        return GLib.SOURCE_REMOVE

    def _append_ollama_reply(self, text: str) -> bool:
        if self.ollama_reply:
            buffer = self.ollama_reply.get_buffer()
            buffer.insert(buffer.get_end_iter(), text)
        return GLib.SOURCE_REMOVE

    def _refresh_model_list(self) -> None:
        if not self.model_list:
            return
        while child := self.model_list.get_first_child():
            self.model_list.remove(child)
        files = self._model_paths()
        if not files:
            empty = Gtk.Label(label=f"No supported model files found. Place GGUF or safetensors files in\n{MODEL_DIR}", xalign=0, wrap=True)
            empty.add_css_class("muted")
            empty.set_margin_top(16)
            empty.set_margin_bottom(10)
            self.model_list.append(empty)
            return
        for path in files:
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
            row.add_css_class("row-line")
            icon = Gtk.Label(label="▤")
            row.append(icon)
            name = Gtk.Label(label=path.name, xalign=0)
            name.set_hexpand(True)
            row.append(name)
            if path.is_dir():
                size_bytes = sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
                kind = "HF checkpoint"
            else:
                size_bytes = path.stat().st_size
                kind = path.suffix[1:].upper()
            size = size_bytes / (1024 ** 3)
            row.append(Gtk.Label(label=f"{size:.2f} GB"))
            tag = Gtk.Label(label=kind)
            tag.add_css_class("tag")
            row.append(tag)
            self.model_list.append(row)

    def _base_model_choices(self) -> list[str]:
        options = {"Choose a local checkpoint or Ollama model": ("", "")}
        options.update({f"Local checkpoint · {path.name}": ("local", str(path)) for path in self._model_paths()})
        options.update({f"Ollama model · {name}": ("ollama", name) for name in self.ollama_model_names})
        self.base_model_options = options
        return list(options)

    def _refresh_base_model_dropdown(self) -> None:
        if not self.model_dropdown:
            return
        item = self.model_dropdown.get_selected_item()
        previous = item.get_string() if item else None
        choices = self._base_model_choices()
        self.model_dropdown.set_model(Gtk.StringList.new(choices))
        self.model_dropdown.set_selected(choices.index(previous) if previous in self.base_model_options else 0)
        self._base_model_changed(self.model_dropdown)

    def _base_model_changed(self, _dropdown: Gtk.DropDown, _pspec: object | None = None) -> None:
        if not self.model_dropdown or not self.model_compatibility_note:
            return
        item = self.model_dropdown.get_selected_item()
        display = item.get_string() if item else ""
        source, _name = self.base_model_options.get(display, ("", ""))
        if source == "ollama":
            self.model_compatibility_note.set_text("Ollama model selected. Ollama models are available for inference; LoRA training needs a compatible source checkpoint and tokenizer.")
            self.model_compatibility_note.remove_css_class("muted")
            self.model_compatibility_note.add_css_class("warning")
        elif source == "local":
            self.model_compatibility_note.set_text("Local checkpoint selected. Architecture and tokenizer compatibility still need backend preflight.")
            self.model_compatibility_note.remove_css_class("warning")
            self.model_compatibility_note.add_css_class("muted")
        else:
            self.model_compatibility_note.set_text("Choose the model you want to fine-tune. Hugging Face downloads include that repository's matching tokenizer.")
            self.model_compatibility_note.remove_css_class("warning")
            self.model_compatibility_note.add_css_class("muted")

    def _choose_model_folder(self, _button: Gtk.Button) -> None:
        dialog = Gtk.FileDialog(title="Choose local model folder")
        dialog.select_folder(self.window, None, self._folder_chosen)

    def _folder_chosen(self, dialog: Gtk.FileDialog, result: Gio.AsyncResult) -> None:
        try:
            folder = dialog.select_folder_finish(result)
            if folder:
                global MODEL_DIR
                MODEL_DIR = Path(folder.get_path())
                self._refresh_model_list()
                self._refresh_base_model_dropdown()
                self._refresh_quant_source_dropdown()
                self._toast(f"Model folder set to {MODEL_DIR}")
        except GLib.Error:
            return

    def _training_page(self) -> Gtk.Widget:
        page = self._page("Fine tuning · LoRA", "Configure a training run", "Choose a local checkpoint, dataset, and Python environment, then start a LoRA job.")
        grid = Gtk.Grid(column_spacing=12, row_spacing=12)
        grid.set_column_homogeneous(True)
        form = self._card("Run configuration")
        search_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.hf_search_entry = Gtk.Entry(placeholder_text="Search by model name or family, e.g. Nemotron")
        self.hf_search_entry.set_hexpand(True)
        self.hf_search_entry.connect("activate", self._search_hf_models)
        search_row.append(self.hf_search_entry)
        self.hf_search_button = Gtk.Button(label="Search")
        self.hf_search_button.add_css_class("secondary")
        self.hf_search_button.connect("clicked", self._search_hf_models)
        search_row.append(self.hf_search_button)
        self._field(form, "Search public Hugging Face models", search_row)
        self.hf_search_results = Gtk.DropDown.new_from_strings(["Search for a model to see matching repositories"])
        self.hf_search_results.connect("notify::selected", self._hf_search_result_selected)
        self._field(form, "Results · checkpoint and tokenizer available", self.hf_search_results)
        self.hf_search_status = Gtk.Label(label="Search results include repositories with model weights, config, and tokenizer files.", xalign=0, wrap=True)
        self.hf_search_status.add_css_class("muted")
        form.append(self.hf_search_status)
        hf_repo_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.hf_repo_entry = Gtk.Entry(placeholder_text="organization/model-name")
        self.hf_repo_entry.set_hexpand(True)
        hf_repo_row.append(self.hf_repo_entry)
        self.checkpoint_download_button = Gtk.Button(label="Download checkpoint + tokenizer")
        self.checkpoint_download_button.add_css_class("secondary")
        self.checkpoint_download_button.connect("clicked", self._download_hf_checkpoint)
        hf_repo_row.append(self.checkpoint_download_button)
        self._field(form, "Model ID · auto-filled from a search result", hf_repo_row)
        self.checkpoint_download_status = Gtk.Label(label="Enter the model ID you want. Megatherium downloads its weights and matching tokenizer from the same repository.", xalign=0, wrap=True)
        self.checkpoint_download_status.add_css_class("muted")
        form.append(self.checkpoint_download_status)
        self.model_dropdown = Gtk.DropDown.new_from_strings(self._base_model_choices())
        self.model_dropdown.connect("notify::selected", self._base_model_changed)
        self._field(form, "Base model", self.model_dropdown)
        self.model_compatibility_note = Gtk.Label(label="Choose a local checkpoint for fine-tuning. Ollama models are also listed for reference.", xalign=0, wrap=True)
        self.model_compatibility_note.add_css_class("muted")
        form.append(self.model_compatibility_note)
        python_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=7)
        preferred_python = os.environ.get("MEGATHERIUM_TRAIN_PYTHON", "")
        supplied_rocm_python = Path.home() / "venv" / "rocm-train-env" / "bin" / "python"
        if not preferred_python and supplied_rocm_python.is_file():
            preferred_python = str(supplied_rocm_python)
        self.training_python_entry = Gtk.Entry(text=preferred_python or sys.executable)
        self.training_python_entry.set_hexpand(True)
        python_row.append(self.training_python_entry)
        python_pick = Gtk.Button(label="Browse")
        python_pick.add_css_class("secondary")
        python_pick.connect("clicked", self._choose_training_python)
        python_row.append(python_pick)
        self._field(form, "Training Python · select your ROCm venv", python_row)
        python_note = Gtk.Label(label="The trainer runs in a separate process using this Python. Select the environment with PyTorch/HIP, Transformers, Datasets, PEFT, and TRL installed.", xalign=0, wrap=True)
        python_note.add_css_class("muted")
        form.append(python_note)
        dataset_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=7)
        self.dataset_entry = Gtk.Entry(placeholder_text="Path to a local dataset file")
        self.dataset_entry.set_hexpand(True)
        self.dataset_entry.connect("changed", self._dataset_path_changed)
        dataset_row.append(self.dataset_entry)
        pick = Gtk.Button(label="Browse")
        pick.add_css_class("secondary")
        pick.connect("clicked", self._choose_dataset)
        dataset_row.append(pick)
        self._field(form, "Training dataset", dataset_row)
        self.dataset_file_status = Gtk.Label(label="No dataset selected. Choose a local file; Megatherium will inspect it after selection.", xalign=0, wrap=True)
        self.dataset_file_status.add_css_class("muted")
        form.append(self.dataset_file_status)
        inspect = Gtk.Button(label="Inspect dataset")
        inspect.add_css_class("secondary")
        inspect.set_halign(Gtk.Align.START)
        inspect.connect("clicked", self._inspect_dataset)
        form.append(inspect)
        self.csv_mapping_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.csv_mapping_box.set_visible(False)
        self.csv_mode = Gtk.DropDown.new_from_strings(["Text column", "Prompt / completion", "Instruction / input / output"])
        self._field(self.csv_mapping_box, "CSV task shape", self.csv_mode)
        mapping_grid = Gtk.Grid(column_spacing=8, row_spacing=6)
        mapping_grid.set_column_homogeneous(True)
        self.csv_columns = [Gtk.DropDown.new_from_strings(["Inspect a CSV first"]) for _ in range(3)]
        self._field(mapping_grid, "Column A · text/prompt/instruction", self.csv_columns[0], 0)
        self._field(mapping_grid, "Column B · completion/output", self.csv_columns[1], 1)
        self._field(mapping_grid, "Column C · optional input", self.csv_columns[2], 2)
        self.csv_mapping_box.append(mapping_grid)
        self._register_responsive_grid(
            mapping_grid,
            [(self.csv_columns[index].get_parent(), index, 0, 1, 1) for index in range(len(self.csv_columns))],
            [(self.csv_columns[index].get_parent(), 0, index, 1, 1) for index in range(len(self.csv_columns))],
        )
        mapping_hint = Gtk.Label(label="Choose the columns, then select Inspect dataset again. This mapping is saved with the manifest.", xalign=0, wrap=True)
        mapping_hint.add_css_class("muted")
        self.csv_mapping_box.append(mapping_hint)
        form.append(self.csv_mapping_box)
        method = Gtk.DropDown.new_from_strings(["LoRA adapter"])
        self._field(form, "Method", method)
        params = Gtk.Grid(column_spacing=10, row_spacing=8)
        params.set_column_homogeneous(True)
        batch = Gtk.SpinButton.new_with_range(1, 16, 1)
        batch.set_value(1)
        seq = Gtk.SpinButton.new_with_range(128, 8192, 128)
        seq.set_value(1024)
        epochs = Gtk.SpinButton.new_with_range(1, 20, 1)
        epochs.set_value(3)
        rank = Gtk.SpinButton.new_with_range(1, 256, 1)
        rank.set_value(16)
        alpha = Gtk.SpinButton.new_with_range(1, 512, 1)
        alpha.set_value(32)
        learning_rate = Gtk.SpinButton.new_with_range(0.000001, 0.01, 0.00001)
        learning_rate.set_digits(6)
        learning_rate.set_value(0.0002)
        self._field(params, "Micro-batch", batch, col=0, row=0)
        self._field(params, "Sequence length", seq, col=1, row=0)
        self._field(params, "Epochs", epochs, col=2, row=0)
        self._field(params, "LoRA rank", rank, col=0, row=1)
        self._field(params, "LoRA alpha", alpha, col=1, row=1)
        self._field(params, "Learning rate", learning_rate, col=2, row=1)
        form.append(params)
        mode = Gtk.CheckButton(label="Enable gradient checkpointing")
        mode.set_active(True)
        form.append(mode)
        self.training_controls = {"micro_batch_size": batch, "sequence_length": seq, "epochs": epochs, "lora_rank": rank, "lora_alpha": alpha, "learning_rate": learning_rate, "gradient_checkpointing": mode}
        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        actions.set_halign(Gtk.Align.END)
        save = Gtk.Button(label="Prepare dataset & save profile")
        save.add_css_class("secondary")
        save.connect("clicked", self._save_training_profile, batch, seq, epochs, method, mode, rank, alpha, learning_rate)
        actions.append(save)
        self.training_start_button = Gtk.Button(label="Start LoRA training")
        self.training_start_button.add_css_class("primary")
        self.training_start_button.connect("clicked", self._save_training_profile, batch, seq, epochs, method, mode, rank, alpha, learning_rate, True)
        actions.append(self.training_start_button)
        self.training_stop_button = Gtk.Button(label="Stop")
        self.training_stop_button.add_css_class("secondary")
        self.training_stop_button.set_sensitive(False)
        self.training_stop_button.connect("clicked", self._stop_training)
        actions.append(self.training_stop_button)
        form.append(actions)
        grid.attach(form, 0, 0, 2, 1)

        tips = self._card("Older workstation notes")
        for heading, detail in (("Start with adapter tuning", "LoRA trains a smaller set of parameters and typically uses less memory."), ("Keep the micro-batch at 1", "Increase only after the backend measures enough free VRAM or RAM."), ("gfx900 needs a compatible stack", "The ROCm runtime and framework build must both support the installed GPU.")):
            line = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
            line.add_css_class("row-line")
            h = Gtk.Label(label=heading, xalign=0)
            h.add_css_class("card-title")
            line.append(h)
            d = Gtk.Label(label=detail, xalign=0, wrap=True)
            d.add_css_class("muted")
            line.append(d)
            tips.append(line)
        grid.attach(tips, 2, 0, 1, 1)
        page.append(grid)
        self._register_responsive_grid(grid, [(form, 0, 0, 2, 1), (tips, 2, 0, 1, 1)], [(form, 0, 0, 1, 1), (tips, 0, 1, 1, 1)])
        preview_card = self._card("Dataset validation and preview")
        preview_text = Gtk.TextView(editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        preview_text.set_size_request(-1, 170)
        preview_text.get_buffer().set_text("Choose a local JSON/JSONL, CSV/TSV, PDF, text, Markdown, or source file and inspect it. Data is processed locally; files are never uploaded.")
        self.dataset_preview = preview_text
        preview_scroll = Gtk.ScrolledWindow(min_content_height=170, max_content_height=250)
        preview_scroll.set_child(preview_text)
        preview_card.append(preview_scroll)
        page.append(preview_card)
        run_card = self._card("Training job output")
        self.training_log = Gtk.TextView(editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.training_log.set_size_request(-1, 150)
        self.training_log.get_buffer().set_text("No training job has been started.")
        run_scroll = Gtk.ScrolledWindow(min_content_height=150, max_content_height=240)
        run_scroll.set_child(self.training_log)
        run_card.append(run_scroll)
        page.append(run_card)
        recipe_card = self._card("Import a training recipe")
        recipe_actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        recipe_help = Gtk.Label(label="JSON settings, Python scripts, and Jupyter notebooks are inspected as data; imported code is never run.", xalign=0, wrap=True)
        recipe_help.add_css_class("muted")
        recipe_help.set_hexpand(True)
        recipe_actions.append(recipe_help)
        import_button = Gtk.Button(label="Import recipe")
        import_button.add_css_class("secondary")
        import_button.connect("clicked", self._choose_recipe)
        recipe_actions.append(import_button)
        recipe_card.append(recipe_actions)
        self.recipe_preview = Gtk.TextView(editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.recipe_preview.set_size_request(-1, 150)
        self.recipe_preview.get_buffer().set_text("Import a supported Unsloth, TRL, or Transformers script/notebook to review recognized settings and unmapped fields.")
        recipe_card.append(self.recipe_preview)
        self.recipe_save_button = Gtk.Button(label="Save reviewed recipe")
        self.recipe_save_button.add_css_class("primary")
        self.recipe_save_button.set_halign(Gtk.Align.END)
        self.recipe_save_button.set_sensitive(False)
        self.recipe_save_button.connect("clicked", self._save_imported_recipe)
        recipe_card.append(self.recipe_save_button)
        self.recipe_apply_button = Gtk.Button(label="Apply compatible settings to form")
        self.recipe_apply_button.add_css_class("secondary")
        self.recipe_apply_button.set_halign(Gtk.Align.END)
        self.recipe_apply_button.set_sensitive(False)
        self.recipe_apply_button.connect("clicked", self._apply_imported_recipe)
        recipe_card.append(self.recipe_apply_button)
        page.append(recipe_card)
        backend_note = Gtk.Label(label=f"Training runs in the selected Python environment as a separate process. Outputs are stored under {Path.home() / '.local/share/megatherium/runs'}.", xalign=0, wrap=True)
        backend_note.add_css_class("warning")
        page.append(backend_note)
        return page

    def _search_hf_models(self, _widget: Gtk.Widget) -> None:
        if not self.hf_search_entry or not self.hf_search_status or not self.hf_search_button:
            return
        query = self.hf_search_entry.get_text().strip()
        if not query:
            self.hf_search_status.set_text("Enter a model name or family to search for.")
            return
        self.hf_search_button.set_sensitive(False)
        self.hf_search_options = {}
        if self.hf_repo_entry:
            self.hf_repo_entry.set_text("")
        if self.hf_search_results:
            self.hf_search_results.set_model(Gtk.StringList.new(["Searching…"]))
            self.hf_search_results.set_selected(0)
        self.hf_search_status.set_text(f"Searching public Hugging Face models for “{query}”…")

        def work() -> None:
            try:
                results: list[dict[str, object]] = search_hf_models(query)
                response: dict[str, object] = {"query": query, "results": results}
            except Exception as error:
                response = {"query": query, "error": str(error)}
            GLib.idle_add(self._hf_model_search_ready, response)

        threading.Thread(target=work, daemon=True).start()

    def _hf_model_search_ready(self, response: dict[str, object]) -> bool:
        if self.hf_search_button:
            self.hf_search_button.set_sensitive(True)
        query = str(response.get("query", ""))
        if self.hf_search_entry and self.hf_search_entry.get_text().strip() != query:
            if self.hf_search_status:
                self.hf_search_status.set_text("Search text changed while results were loading. Search again for the current text.")
            return GLib.SOURCE_REMOVE
        if "error" in response:
            if self.hf_search_status:
                self.hf_search_status.set_text(f"Search failed: {response['error']}")
            if self.hf_search_results:
                self.hf_search_results.set_model(Gtk.StringList.new(["Search failed · try again"]))
            self.hf_search_options = {}
            return GLib.SOURCE_REMOVE

        results = response.get("results", [])
        if not isinstance(results, list):
            results = []
        self.hf_search_options = {}
        choices = ["Select a checkpoint-tokenizer result"]
        for result in results:
            if not isinstance(result, dict):
                continue
            repo_id = result.get("id")
            if not isinstance(repo_id, str):
                continue
            license_name = str(result.get("license", "license not listed"))
            display = f"{repo_id} · {int(result.get('downloads', 0)):,} downloads · {license_name}"
            choices.append(display)
            self.hf_search_options[display] = result
        if self.hf_search_results:
            self.hf_search_results.set_model(Gtk.StringList.new(choices))
            self.hf_search_results.set_selected(0)
        if self.hf_search_status:
            count = len(self.hf_search_options)
            if count:
                self.hf_search_status.set_text(f"Found {count} public model repositories for “{query}”. Results contain model weights, config, and a tokenizer; select one to fill its model ID.")
            else:
                self.hf_search_status.set_text(f"No public text-generation repositories for “{query}” contained both supported model weights and tokenizer files.")
        return GLib.SOURCE_REMOVE

    def _hf_search_result_selected(self, dropdown: Gtk.DropDown, _pspec: object | None = None) -> None:
        if not self.hf_repo_entry:
            return
        item = dropdown.get_selected_item()
        display = item.get_string() if item else ""
        result = self.hf_search_options.get(display)
        if not result:
            return
        repo_id = str(result["id"])
        self.hf_repo_entry.set_text(repo_id)
        if self.hf_search_status:
            license_name = str(result.get("license", "license not listed"))
            downloads = int(result.get("downloads", 0))
            self.hf_search_status.set_text(f"Selected {repo_id} · {downloads:,} downloads · {license_name}. The downloaded repository contains this model's own tokenizer.")

    def _download_hf_checkpoint(self, _button: Gtk.Button) -> None:
        if not self.hf_repo_entry or not self.checkpoint_download_status or not self.checkpoint_download_button:
            return
        repo_id = self.hf_repo_entry.get_text().strip().strip("/")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", repo_id):
            self.checkpoint_download_status.set_text("Enter a Hugging Face model ID in the form organization/model-name.")
            return
        folder_name = "hf-" + repo_id.replace("/", "--")
        destination = MODEL_DIR / folder_name
        if destination.is_dir() and all(self._is_hf_checkpoint(destination)):
            self.checkpoint_download_status.set_text(f"Already installed: {destination}")
            self._select_local_checkpoint(destination)
            return
        if destination.exists():
            self.checkpoint_download_status.set_text(f"A partial or incompatible folder already exists at {destination}. Move it out of the model library before installing again.")
            return
        self.checkpoint_download_button.set_sensitive(False)
        self.checkpoint_download_status.set_text(f"Preparing {repo_id}. Its model files and tokenizer will be downloaded together; the app remains responsive and interrupted files can resume on retry.")
        stage = MODEL_DIR / f".installing-{folder_name}"

        def download() -> None:
            try:
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                last_update = [0.0]

                def progress(file_name: str, done: int, total: int) -> None:
                    now = time.monotonic()
                    if now - last_update[0] >= 0.5 or (total and done >= total):
                        last_update[0] = now
                        GLib.idle_add(self._checkpoint_download_progress, repo_id, file_name, done, total)

                download_checkpoint_repository(repo_id, stage, progress)
                if not all(self._is_hf_checkpoint(stage)):
                    raise RuntimeError("Download completed, but expected weights, config, or tokenizer files are missing")
                if destination.exists():
                    raise FileExistsError(f"Destination already exists: {destination}")
                os.replace(stage, destination)
                GLib.idle_add(self._checkpoint_download_finished, repo_id, str(destination), "")
            except Exception as error:
                GLib.idle_add(self._checkpoint_download_finished, repo_id, str(stage), str(error))

        threading.Thread(target=download, daemon=True).start()

    def _checkpoint_download_progress(self, repo_id: str, file_name: str, done: int, total: int) -> bool:
        if not self.checkpoint_download_status:
            return GLib.SOURCE_REMOVE
        done_gib = done / (1024 ** 3)
        if total > 0:
            percentage = min(100, int(done * 100 / total))
            total_gib = total / (1024 ** 3)
            self.checkpoint_download_status.set_text(f"Downloading {repo_id}: {percentage}% · {done_gib:.2f} / {total_gib:.2f} GB\n{file_name}")
        else:
            self.checkpoint_download_status.set_text(f"Downloading {repo_id} · {done_gib:.2f} GB\n{file_name}")
        return GLib.SOURCE_REMOVE

    @staticmethod
    def _is_hf_checkpoint(folder: Path) -> tuple[bool, bool, bool]:
        has_config = (folder / "config.json").is_file()
        has_tokenizer = any((folder / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "vocab.json"))
        has_weights = any(folder.glob("*.safetensors")) or any(folder.glob("*.bin"))
        return has_config, has_tokenizer, has_weights

    def _checkpoint_download_finished(self, repo_id: str, path: str, error: str) -> bool:
        if self.checkpoint_download_button:
            self.checkpoint_download_button.set_sensitive(True)
        if error:
            if self.checkpoint_download_status:
                self.checkpoint_download_status.set_text(f"Could not download {repo_id}: {error}. Partial files are kept in {path}; retry to resume.")
            return GLib.SOURCE_REMOVE
        installed = Path(path)
        if self.checkpoint_download_status:
            self.checkpoint_download_status.set_text(f"Installed {repo_id}, including its checkpoint and matching tokenizer, in {installed}.")
        self._refresh_model_list()
        self._refresh_base_model_dropdown()
        self._refresh_quant_source_dropdown()
        self._select_local_checkpoint(installed)
        return GLib.SOURCE_REMOVE

    def _select_local_checkpoint(self, path: Path) -> None:
        if not self.model_dropdown:
            return
        self._refresh_base_model_dropdown()
        for index, display in enumerate(self.base_model_options):
            source, selected = self.base_model_options[display]
            if source == "local" and selected == str(path):
                self.model_dropdown.set_selected(index)
                break

    def _field(self, parent: Gtk.Widget, label: str, control: Gtk.Widget, col: int = 0, row: int = 0) -> None:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        label_widget = Gtk.Label(label=label, xalign=0)
        label_widget.add_css_class("metric-label")
        box.append(label_widget)
        box.append(control)
        if isinstance(parent, Gtk.Grid):
            parent.attach(box, col, row, 1, 1)
        else:
            parent.append(box)

    def _choose_dataset(self, _button: Gtk.Button) -> None:
        dialog = Gtk.FileDialog(title="Choose local training dataset")
        file_filter = Gtk.FileFilter()
        file_filter.set_name("JSON, JSONL, CSV/TSV, text, Markdown, and source files")
        for pattern in ("*.json", "*.JSON", "*.jsonl", "*.JSONL"):
            file_filter.add_pattern(pattern)
        for extension in sorted(TABLE_EXTENSIONS):
            file_filter.add_pattern(f"*{extension}")
            file_filter.add_pattern(f"*{extension.upper()}")
        for extension in sorted(PDF_EXTENSIONS):
            file_filter.add_pattern(f"*{extension}")
            file_filter.add_pattern(f"*{extension.upper()}")
        for extension in sorted(TEXT_EXTENSIONS):
            file_filter.add_pattern(f"*{extension}")
            file_filter.add_pattern(f"*{extension.upper()}")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(file_filter)
        all_files = Gtk.FileFilter()
        all_files.set_name("All files")
        all_files.add_pattern("*")
        filters.append(all_files)
        dialog.set_filters(filters)
        dialog.open(self.window, None, self._dataset_chosen)

    def _dataset_chosen(self, dialog: Gtk.FileDialog, result: Gio.AsyncResult) -> None:
        try:
            file = dialog.open_finish(result)
        except GLib.Error as error:
            message = error.message.lower()
            if "cancel" not in message and "dismiss" not in message:
                self._set_dataset_file_status(f"Could not open the selected file: {error.message}")
                self._set_dataset_preview(f"File selection failed: {error.message}")
            return
        if not file or not self.dataset_entry:
            return
        path = file.get_path()
        if not path:
            self._set_dataset_file_status("That source does not expose a local file path. Choose a file stored on this computer.")
            self._set_dataset_preview("Dataset import currently reads local files. Copy or download this file to this computer, then choose it again.")
            return
        local_file = Path(path)
        try:
            if not local_file.is_file():
                raise FileNotFoundError(path)
            size = local_file.stat().st_size
        except OSError as error:
            self._set_dataset_file_status(f"Selected path cannot be read: {error}")
            self._set_dataset_preview(f"Could not read the selected file at {path}: {error}")
            return
        self.dataset_entry.set_text(str(local_file))
        self.dataset_entry.set_tooltip_text(str(local_file))
        self._set_dataset_file_status(f"Selected {local_file.name} · {self._format_bytes(size)}. Inspecting its format and records…")
        self._inspect_dataset(None)

    def _inspect_dataset(self, _button: Gtk.Button) -> None:
        path = self.dataset_entry.get_text().strip() if self.dataset_entry else ""
        if not path or not self.dataset_preview:
            self._set_dataset_file_status("No dataset file is selected yet.")
            self._set_dataset_preview("Choose a supported local dataset file first.")
            return
        self.dataset_inspected_path = None
        self.dataset_inspection = None
        mapping = self._selected_csv_mapping() if Path(path).suffix.lower() in TABLE_EXTENSIONS and self.csv_headers_path == path else None
        self._set_dataset_preview("Reading and validating the selected file locally…")

        def work() -> None:
            try:
                result = inspect_dataset(path, mapping)
            except (OSError, UnicodeError, ValueError, csv.Error) as error:
                result = {"error": str(error), "path": path}
            GLib.idle_add(self._dataset_inspection_ready, result)

        threading.Thread(target=work, daemon=True).start()

    def _dataset_path_changed(self, _entry: Gtk.Entry) -> None:
        self.dataset_inspected_path = None
        self.dataset_inspection = None
        self.csv_headers_path = None
        self.dataset_mapping = None
        if self.csv_mapping_box:
            self.csv_mapping_box.set_visible(False)
        if self.dataset_file_status:
            typed_path = _entry.get_text().strip()
            if typed_path:
                self._set_dataset_file_status(f"Dataset path changed to {Path(typed_path).name}. Inspect it before preparing the run profile.")
            else:
                self._set_dataset_file_status("No dataset selected. Choose a local file to inspect it.")
        if self.dataset_preview:
            self._set_dataset_preview("Dataset path changed. Inspect the selected file before saving a training profile.")

    def _dataset_inspection_ready(self, result: dict[str, object]) -> bool:
        if self.dataset_entry and self.dataset_entry.get_text().strip() != result.get("path"):
            self._set_dataset_file_status("The selected path changed during inspection. Inspect the current file again.")
            self._set_dataset_preview("Dataset path changed while inspection was running. Inspect the currently selected file.")
            return GLib.SOURCE_REMOVE
        if "error" in result:
            self._set_dataset_file_status(f"Could not load {Path(str(result.get('path', 'dataset'))).name}: {result['error']}")
            self._set_dataset_preview(f"Could not read dataset: {result['error']}")
            self._toast("Dataset inspection failed")
            return GLib.SOURCE_REMOVE

        self.dataset_inspection = result
        self.dataset_inspected_path = str(result["path"])
        if result.get("mapping_required"):
            self.csv_headers_path = str(result["path"])
            headers = ["(none)", *result["headers"]]
            for dropdown in self.csv_columns:
                dropdown.set_model(Gtk.StringList.new(headers))
                dropdown.set_selected(0)
            self._select_csv_column(self.csv_columns[0], result["headers"], ("text", "prompt", "instruction"))
            self._select_csv_column(self.csv_columns[1], result["headers"], ("completion", "output"))
            self._select_csv_column(self.csv_columns[2], result["headers"], ("input",))
            if self.csv_mapping_box:
                self.csv_mapping_box.set_visible(True)
            self._set_dataset_file_status(f"Loaded {Path(str(result['path'])).name}; {len(result['headers'])} columns found. Choose a mapping, then inspect again.")
            self._set_dataset_preview("CSV/TSV columns found: " + ", ".join(result["headers"]) + "\nChoose the task shape and columns above, then inspect again to validate rows.")
            self._toast("Choose CSV column mapping")
            return GLib.SOURCE_REMOVE
        self.dataset_mapping = result.get("mapping")
        schema_labels = {"chat": "chat messages", "instruction_output": "instruction / input / output", "prompt_completion": "prompt / completion", "text": "plain text or code", "pdf_text": "PDF extracted text"}
        lines = [f"Records: {result['valid_records']} valid / {result['total_records']} records", f"Detected schema: {schema_labels.get(result['schema'], 'unknown')}"]
        if result.get("mapping"):
            lines.append(f"Column mapping: {result['mapping']}")
        issues = result["issues"]
        if issues:
            lines.append("\nIssues:")
            lines.extend(f"• {issue}" for issue in issues)
            if result["issues_truncated"]:
                lines.append(f"• And {result['issues_truncated']} more issue(s).")
        samples = result["samples"]
        if samples:
            lines.append("\nPreview:")
            for sample_index, sample in enumerate(samples, start=1):
                lines.append(f"Example {sample_index}")
                if "text" in sample:
                    content = sample["text"].replace("\n", " ")
                    lines.append(f"  text: {content[:217] + '…' if len(content) > 220 else content}")
                else:
                    for message in sample["messages"]:
                        content = message["content"].replace("\n", " ")
                        if len(content) > 220:
                            content = content[:217] + "…"
                        lines.append(f"  {message['role']}: {content}")
        if not result["valid_records"]:
            lines.append("\nNo usable records found. Fix the file before preparing a dataset.")
            self._set_dataset_file_status(f"Loaded {Path(str(result['path'])).name}, but found no usable records.")
        elif result["invalid_records"]:
            lines.append("\nInvalid records will be excluded from the prepared dataset; the source file remains unchanged.")
            self._set_dataset_file_status(f"Loaded {Path(str(result['path'])).name} · {result['valid_records']} usable records. Invalid rows will be excluded when prepared.")
        else:
            lines.append("\nAll records passed validation. The source file remains unchanged.")
            self._set_dataset_file_status(f"Loaded {Path(str(result['path'])).name} · {result['valid_records']} usable records. Ready to prepare the dataset.")
        self._set_dataset_preview("\n".join(lines))
        self._toast("Dataset inspection complete")
        return GLib.SOURCE_REMOVE

    def _set_dataset_preview(self, text: str) -> None:
        if self.dataset_preview:
            self.dataset_preview.get_buffer().set_text(text)

    def _set_dataset_file_status(self, text: str) -> None:
        if self.dataset_file_status:
            self.dataset_file_status.set_text(text)

    @staticmethod
    def _format_bytes(size: int) -> str:
        units = ("B", "KB", "MB", "GB")
        amount = float(size)
        for unit in units:
            if amount < 1024 or unit == units[-1]:
                return f"{amount:.1f} {unit}" if unit != "B" else f"{size} B"
            amount /= 1024
        return f"{amount:.1f} GB"

    def _select_csv_column(self, dropdown: Gtk.DropDown, headers: list[str], candidates: tuple[str, ...]) -> None:
        lowered = {header.lower(): index + 1 for index, header in enumerate(headers)}
        for candidate in candidates:
            if candidate in lowered:
                dropdown.set_selected(lowered[candidate])
                return

    def _selected_csv_mapping(self) -> dict[str, str | None] | None:
        if not self.csv_mode or not self.csv_columns:
            return None
        selected = [dropdown.get_selected_item().get_string() if dropdown.get_selected_item() else "(none)" for dropdown in self.csv_columns]
        columns = [None if value == "(none)" else value for value in selected]
        mode_index = self.csv_mode.get_selected()
        if mode_index == 0:
            return {"mode": "text", "text": columns[0]}
        if mode_index == 1:
            return {"mode": "prompt_completion", "prompt": columns[0], "completion": columns[1]}
        return {"mode": "instruction_output", "instruction": columns[0], "output": columns[1], "input": columns[2]}

    def _choose_training_python(self, _button: Gtk.Button) -> None:
        dialog = Gtk.FileDialog(title="Choose the Python executable in your training environment")
        dialog.open(self.window, None, self._training_python_chosen)

    def _training_python_chosen(self, dialog: Gtk.FileDialog, result: Gio.AsyncResult) -> None:
        try:
            file = dialog.open_finish(result)
        except GLib.Error as error:
            if "cancel" not in error.message.lower() and "dismiss" not in error.message.lower():
                self._append_training_log(f"Could not choose Python executable: {error.message}")
            return
        if file and file.get_path() and self.training_python_entry:
            self.training_python_entry.set_text(file.get_path())

    def _save_training_profile(self, _button: Gtk.Button, batch: Gtk.SpinButton, seq: Gtk.SpinButton, epochs: Gtk.SpinButton, method: Gtk.DropDown, checkpoint: Gtk.CheckButton, rank: Gtk.SpinButton, alpha: Gtk.SpinButton, learning_rate: Gtk.SpinButton, launch: bool = False) -> None:
        if launch and self.training_process and self.training_process.poll() is None:
            self._toast("A training job is already running")
            return
        dataset_path = self.dataset_entry.get_text().strip() if self.dataset_entry else ""
        if not dataset_path or self.dataset_inspected_path != dataset_path or not self.dataset_inspection or not self.dataset_inspection.get("valid_records"):
            if not dataset_path:
                message = "Choose a dataset file first."
            elif self.dataset_inspected_path != dataset_path or not self.dataset_inspection:
                message = "Inspect the selected dataset before preparing this profile."
            else:
                message = "This file has no usable records. Choose or fix a dataset before preparing the profile."
            self._set_dataset_file_status(message)
            self._set_dataset_preview(message)
            self._toast("Inspect a valid dataset before saving this profile")
            return
        selected_display = self.model_dropdown.get_selected_item().get_string() if self.model_dropdown and self.model_dropdown.get_selected_item() else ""
        model_source, selected = self.base_model_options.get(selected_display, ("", ""))
        if model_source not in {"local", "ollama"}:
            self._toast("Choose the model you want to fine-tune")
            return
        if launch and model_source != "local":
            self._toast("Choose a local Hugging Face checkpoint; Ollama models are inference-only")
            return
        if launch and not Path(selected).is_dir():
            self._toast("Training needs a local Hugging Face checkpoint folder with its matching tokenizer")
            return
        python_path = self.training_python_entry.get_text().strip() if self.training_python_entry else sys.executable
        if launch and (not Path(python_path).is_file() or not os.access(python_path, os.X_OK)):
            self._toast("Choose an executable Python from your training environment")
            return
        mapping = self.dataset_mapping
        status = "profile_only_backend_not_connected_model_needs_compatible_source_checkpoint" if model_source == "ollama" else "profile_only_backend_not_connected"
        profile: dict[str, object] = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "source_dataset": dataset_path, "source_column_mapping": mapping, "method": method.get_selected_item().get_string(), "micro_batch": batch.get_value_as_int(), "sequence_length": seq.get_value_as_int(), "epochs": epochs.get_value_as_int(), "lora_rank": rank.get_value_as_int(), "lora_alpha": alpha.get_value_as_int(), "learning_rate": learning_rate.get_value(), "gradient_checkpointing": checkpoint.get_active(), "model": selected, "model_source": model_source, "status": "queued" if launch else status}
        if launch:
            profile["training_python"] = python_path
            self.training_launch_after_prepare = True
            if self.training_start_button:
                self.training_start_button.set_sensitive(False)
            self._append_training_log("Preparing the dataset and checking the selected model and backend…")
        self._set_dataset_preview("Preparing a clean, normalized local dataset and recording its manifest…")

        def work() -> None:
            try:
                manifest = prepare_dataset(dataset_path, DATASET_DIR, mapping)
                GLib.idle_add(self._dataset_prepared, profile, manifest)
            except (OSError, UnicodeError, ValueError, csv.Error) as error:
                GLib.idle_add(self._dataset_prepare_failed, str(error))

        threading.Thread(target=work, daemon=True).start()

    def _choose_recipe(self, _button: Gtk.Button) -> None:
        dialog = Gtk.FileDialog(title="Import recipe for review")
        recipe_filter = Gtk.FileFilter()
        recipe_filter.set_name("Recipe JSON, Python scripts, and Jupyter notebooks")
        recipe_filter.add_pattern("*.json")
        recipe_filter.add_pattern("*.py")
        recipe_filter.add_pattern("*.ipynb")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(recipe_filter)
        dialog.set_filters(filters)
        dialog.open(self.window, None, self._recipe_chosen)

    def _recipe_chosen(self, dialog: Gtk.FileDialog, result: Gio.AsyncResult) -> None:
        try:
            file = dialog.open_finish(result)
        except GLib.Error:
            return
        if not file or not file.get_path():
            return
        path = file.get_path()
        if self.recipe_preview:
            self.recipe_preview.get_buffer().set_text("Parsing source as data only. No script or notebook cell will be executed…")
        if self.recipe_save_button:
            self.recipe_save_button.set_sensitive(False)
        self.imported_recipe = None

        def work() -> None:
            try:
                result_data: dict[str, object] = {"recipe": import_recipe(path)}
            except (OSError, ValueError, UnicodeError) as error:
                result_data = {"error": str(error)}
            GLib.idle_add(self._recipe_import_ready, result_data)

        threading.Thread(target=work, daemon=True).start()

    def _recipe_import_ready(self, result: dict[str, object]) -> bool:
        if "error" in result:
            self._set_recipe_preview(f"Recipe import failed: {result['error']}")
            self._toast("Recipe import failed")
            return GLib.SOURCE_REMOVE
        recipe = result["recipe"]
        self.imported_recipe = recipe
        settings = recipe["settings"]
        lines = ["Import complete · source code was not executed", f"Recognized settings ({len(settings)}):"]
        lines.extend(f"  {key}: {json.dumps(value, ensure_ascii=False)}" for key, value in sorted(settings.items()))
        unmapped = recipe["unmapped_fields"]
        dynamic = recipe["dynamic_values"]
        lines.append(f"\nUnmapped settings ({len(unmapped)}):")
        lines.extend(f"  {field}" for field in unmapped)
        lines.append(f"\nValues requiring manual review ({len(dynamic)}):")
        lines.extend(f"  {field}" for field in dynamic)
        conflicts = recipe.get("conflicts", [])
        if conflicts:
            lines.append(f"\nConflicting values (review before use): {', '.join(conflicts)}")
        source = recipe["source"]
        lines.append(f"\nSource: {source['path']}\nSHA-256: {source['sha256']}")
        self._set_recipe_preview("\n".join(lines))
        if self.recipe_save_button:
            self.recipe_save_button.set_sensitive(True)
        if self.recipe_apply_button:
            self.recipe_apply_button.set_sensitive(True)
        self._toast("Recipe ready for review")
        return GLib.SOURCE_REMOVE

    def _set_recipe_preview(self, text: str) -> None:
        if self.recipe_preview:
            self.recipe_preview.get_buffer().set_text(text)

    def _save_imported_recipe(self, _button: Gtk.Button) -> None:
        if self.imported_recipe:
            self._save_profile("recipes", self.imported_recipe)

    def _apply_imported_recipe(self, _button: Gtk.Button) -> None:
        if not self.imported_recipe:
            return
        settings = self.imported_recipe.get("settings", {})
        applied: list[str] = []
        skipped: list[str] = []
        for key in ("micro_batch_size", "sequence_length", "epochs", "lora_rank", "lora_alpha", "learning_rate"):
            value = settings.get(key)
            control = self.training_controls.get(key)
            if value is None:
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not control:
                skipped.append(f"{key}: unsupported value")
                continue
            if value < control.get_adjustment().get_lower() or value > control.get_adjustment().get_upper():
                skipped.append(f"{key}: {value} is outside the form range")
                continue
            if key != "learning_rate" and int(value) != value:
                skipped.append(f"{key}: expected a whole number")
                continue
            if isinstance(control, Gtk.SpinButton):
                control.set_value(value)
                applied.append(key)
        checkpoint = settings.get("gradient_checkpointing")
        if checkpoint is not None:
            control = self.training_controls.get("gradient_checkpointing")
            if isinstance(checkpoint, bool) and isinstance(control, Gtk.CheckButton):
                control.set_active(checkpoint)
                applied.append("gradient_checkpointing")
            else:
                skipped.append("gradient_checkpointing: expected true/false")

        model = settings.get("model")
        if model is not None:
            displays = [display for display, (_source, name) in self.base_model_options.items() if name == model or Path(name).name == model]
            if isinstance(model, str) and displays and self.model_dropdown:
                current = self.model_dropdown.get_selected_item()
                display = current.get_string() if current else displays[0]
                chosen = display if display in displays else displays[0]
                self.model_dropdown.set_selected(list(self.base_model_options).index(chosen))
                applied.append("model")
            else:
                skipped.append("model: no exactly matching local or Ollama model was found")
        dataset = settings.get("dataset")
        if dataset is not None:
            if isinstance(dataset, str) and Path(dataset).is_file() and self.dataset_entry:
                self.dataset_entry.set_text(dataset)
                applied.append("dataset")
            else:
                skipped.append("dataset: source is not an existing local file")
        lines = ["\n\nRecipe application:", f"Applied: {', '.join(applied) if applied else 'none'}", f"Skipped: {', '.join(skipped) if skipped else 'none'}", "Other settings remain visible in the recipe review and are not applied to this form."]
        current = self._text_view_contents(self.recipe_preview)
        self._set_recipe_preview(current + "\n".join(lines))

    def _text_view_contents(self, view: Gtk.TextView | None) -> str:
        if not view:
            return ""
        buffer = view.get_buffer()
        return buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True)

    def _dataset_prepared(self, profile: dict[str, object], manifest: dict[str, object]) -> bool:
        profile.update({"dataset": manifest["prepared_path"], "dataset_format": manifest["dataset_format"], "source_schema": manifest["source_schema"], "dataset_records": manifest["valid_records"], "excluded_records": manifest["excluded_records"], "dataset_sha256": manifest["prepared_sha256"], "dataset_manifest": str(Path(str(manifest["prepared_path"])).with_suffix(".manifest.json"))})
        if not self._save_profile("training", profile):
            if self.training_launch_after_prepare:
                self.training_launch_after_prepare = False
                if self.training_start_button:
                    self.training_start_button.set_sensitive(True)
            self._set_dataset_preview(f"Prepared dataset is available at {manifest['prepared_path']}, but the training profile could not be saved.")
            return GLib.SOURCE_REMOVE
        excluded = manifest["excluded_records"]
        note = f"Prepared {manifest['valid_records']} {manifest['source_schema']} records at {manifest['prepared_path']}."
        if excluded:
            note += f" Excluded {excluded} invalid record(s); see the manifest."
        self._set_dataset_file_status(f"Prepared {manifest['valid_records']} records from {Path(str(profile['source_dataset'])).name}.")
        self._set_dataset_preview(note + "\nSource file remains unchanged.")
        if self.training_launch_after_prepare:
            self.training_launch_after_prepare = False
            self._launch_training(profile)
        else:
            self._toast("Prepared dataset and saved training profile")
        return GLib.SOURCE_REMOVE

    def _dataset_prepare_failed(self, message: str) -> bool:
        if self.training_launch_after_prepare:
            self.training_launch_after_prepare = False
            if self.training_start_button:
                self.training_start_button.set_sensitive(True)
        self._set_dataset_file_status(f"Dataset preparation failed: {message}")
        self._set_dataset_preview(f"Dataset preparation failed: {message}")
        self._toast("Dataset preparation failed; no training profile was saved")
        return GLib.SOURCE_REMOVE

    def _launch_training(self, profile: dict[str, object]) -> None:
        run_root = Path.home() / ".local" / "share" / "megatherium" / "runs"
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run_dir = run_root / f"lora-{run_id}"
        output_dir = run_dir / "adapter"
        python_path = str(profile["training_python"])
        config = {
            "model": str(profile["model"]),
            "dataset": str(profile["dataset"]),
            "output_dir": str(output_dir),
            "method": str(profile["method"]),
            "micro_batch_size": int(profile["micro_batch"]),
            "sequence_length": int(profile["sequence_length"]),
            "epochs": int(profile["epochs"]),
            "lora_rank": int(profile["lora_rank"]),
            "lora_alpha": int(profile["lora_alpha"]),
            "learning_rate": float(profile["learning_rate"]),
            "gradient_checkpointing": bool(profile["gradient_checkpointing"]),
        }
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            config_path = run_dir / "training-config.json"
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            profile["run_dir"] = str(run_dir)
            profile["status"] = "starting"
            profile["training_config"] = str(config_path)
            if not self._save_profile("training", profile):
                raise OSError("Could not save the training run profile")
            worker = Path(__file__).resolve().parent / "training_worker.py"
            process = subprocess.Popen([python_path, "-u", str(worker), "--config", str(config_path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        except (OSError, ValueError) as error:
            if self.training_start_button:
                self.training_start_button.set_sensitive(True)
            self._append_training_log(f"Could not start training: {error}")
            self._toast("Training could not be started")
            return
        self.training_process = process
        if self.training_stop_button:
            self.training_stop_button.set_sensitive(True)
        self._append_training_log(f"Starting worker with {python_path}\nRun files: {run_dir}")

        def read_output() -> None:
            assert process.stdout is not None
            for raw_line in process.stdout:
                line = raw_line.rstrip()
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    message = line
                else:
                    kind = event.get("event", "worker")
                    message = f"[{kind}] " + (event.get("message") or event.get("error") or json.dumps({k: v for k, v in event.items() if k not in {"event", "time", "traceback"}}, ensure_ascii=False))
                    if event.get("traceback"):
                        message += "\n" + event["traceback"]
                GLib.idle_add(self._append_training_log, message)
            return_code = process.wait()
            GLib.idle_add(self._training_finished, return_code, str(run_dir))

        threading.Thread(target=read_output, daemon=True).start()

    def _append_training_log(self, message: str) -> bool:
        if self.training_log:
            buffer = self.training_log.get_buffer()
            current = buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True)
            if current == "No training job has been started.":
                current = ""
            buffer.set_text((current + "\n" + message).strip())
        return GLib.SOURCE_REMOVE

    def _stop_training(self, _button: Gtk.Button) -> None:
        process = self.training_process
        if process and process.poll() is None:
            process.terminate()
            self._append_training_log("Stop requested. The worker is shutting down; inspect the run folder to confirm whether a complete checkpoint was saved.")

    def _training_finished(self, return_code: int, run_dir: str) -> bool:
        self.training_process = None
        if self.training_start_button:
            self.training_start_button.set_sensitive(True)
        if self.training_stop_button:
            self.training_stop_button.set_sensitive(False)
        if return_code == 0:
            self._append_training_log(f"Training completed. Adapter and run metadata: {run_dir}")
            self._toast("LoRA training completed")
        else:
            self._append_training_log(f"Training worker exited with status {return_code}. See the output above for the preflight or training error.")
            self._toast("Training failed; inspect the job output")
        return GLib.SOURCE_REMOVE

    def _quantization_page(self) -> Gtk.Widget:
        page = self._page("Model optimization", "Quantize a local model", "Convert Hugging Face checkpoints or quantize GGUF files into smaller local models.")
        grid = Gtk.Grid(column_spacing=12, row_spacing=12)
        grid.set_column_homogeneous(True)
        form = self._card("Conversion settings")
        self.quant_source_dropdown = Gtk.DropDown.new_from_strings(["Choose a model file or checkpoint"])
        self.quant_source_dropdown.connect("notify::selected", self._quant_source_changed)
        self._refresh_quant_source_dropdown()
        self._field(form, "Source · GGUF file or Hugging Face checkpoint", self.quant_source_dropdown)
        self.quant_format_dropdown = Gtk.DropDown.new_from_strings(["GGUF · Q4_K_M", "GGUF · Q4_0", "GGUF · Q5_K_M", "GGUF · Q8_0", "GGUF · IQ3_M"])
        self.quant_format_dropdown.connect("notify::selected", self._quant_format_changed)
        self._field(form, "Quantization format", self.quant_format_dropdown)
        output_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.quant_output_entry = Gtk.Entry(placeholder_text="Choose where to save the quantized .gguf file")
        self.quant_output_entry.set_hexpand(True)
        self.quant_output_entry.connect("changed", self._quant_output_changed)
        output_row.append(self.quant_output_entry)
        output_pick = Gtk.Button(label="Save as…")
        output_pick.add_css_class("secondary")
        output_pick.connect("clicked", self._choose_quant_output)
        output_row.append(output_pick)
        self._field(form, "Output file", output_row)
        self.quant_threads = Gtk.SpinButton.new_with_range(1, max(1, os.cpu_count() or 1), 1)
        self.quant_threads.set_value(min(8, os.cpu_count() or 1))
        self._field(form, "CPU threads", self.quant_threads)
        tool_ready = (QUANT_TOOL_DIR / "bin" / "llama-quantize").is_file()
        converter_ready = (QUANT_TOOL_DIR / "convert_hf_to_gguf.py").is_file()
        tool_message = (f"llama.cpp quantizer and Hugging Face converter are ready at {QUANT_TOOL_DIR}. Conversion uses the selected Python environment." if tool_ready and converter_ready else f"GGUF quantizer is ready at {QUANT_TOOL_DIR}, but the Hugging Face converter is missing." if tool_ready else f"Quantizer is missing. Install llama.cpp tools at {QUANT_TOOL_DIR} or set MEGATHERIUM_LLAMA_CPP_DIR.")
        quant_note = Gtk.Label(label=tool_message, xalign=0, wrap=True)
        quant_note.add_css_class("warning")
        form.append(quant_note)
        quant_actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        quant_actions.set_halign(Gtk.Align.END)
        save = Gtk.Button(label="Save profile")
        save.add_css_class("secondary")
        save.connect("clicked", self._save_quant_profile, self.quant_source_dropdown, self.quant_format_dropdown)
        quant_actions.append(save)
        self.quant_start_button = Gtk.Button(label="Start quantization")
        self.quant_start_button.add_css_class("primary")
        self.quant_start_button.connect("clicked", self._start_quantization)
        self.quant_start_button.set_sensitive(tool_ready)
        quant_actions.append(self.quant_start_button)
        self.quant_stop_button = Gtk.Button(label="Stop")
        self.quant_stop_button.add_css_class("secondary")
        self.quant_stop_button.set_sensitive(False)
        self.quant_stop_button.connect("clicked", self._stop_quantization)
        quant_actions.append(self.quant_stop_button)
        form.append(quant_actions)
        grid.attach(form, 0, 0, 2, 1)
        guide = self._card("Format guide")
        for label, value in (("Q4", "Smaller footprint for constrained RAM or VRAM."), ("Q5", "Middle ground between quality and storage."), ("Q8", "Higher precision with a larger memory requirement.")):
            row = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
            row.add_css_class("row-line")
            heading = Gtk.Label(label=label, xalign=0)
            heading.add_css_class("card-title")
            row.append(heading)
            text = Gtk.Label(label=value, xalign=0, wrap=True)
            text.add_css_class("muted")
            row.append(text)
            guide.append(row)
        grid.attach(guide, 2, 0, 1, 1)
        page.append(grid)
        self._register_responsive_grid(grid, [(form, 0, 0, 2, 1), (guide, 2, 0, 1, 1)], [(form, 0, 0, 1, 1), (guide, 0, 1, 1, 1)])
        self.quant_status = Gtk.Label(label="Choose a source model and output filename to begin.", xalign=0, wrap=True)
        self.quant_status.add_css_class("muted")
        page.append(self.quant_status)
        quant_run_card = self._card("Quantization job output")
        self.quant_log = Gtk.TextView(editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.quant_log.set_size_request(-1, 180)
        self.quant_log.get_buffer().set_text("Quantizer messages and conversion progress will appear here.")
        quant_scroll = Gtk.ScrolledWindow(min_content_height=180, max_content_height=280)
        quant_scroll.set_child(self.quant_log)
        quant_run_card.append(quant_scroll)
        page.append(quant_run_card)
        return page

    def _selected_quant_source(self) -> Path | None:
        if not self.quant_source_dropdown:
            return None
        item = self.quant_source_dropdown.get_selected_item()
        return self.quant_source_options.get(item.get_string()) if item else None

    def _refresh_quant_source_dropdown(self) -> None:
        if not self.quant_source_dropdown:
            return
        current = self._selected_quant_source()
        choices = ["Choose a model file or checkpoint"]
        options: dict[str, Path] = {}
        for path in self._model_paths():
            label = f"{path.name} · {'Hugging Face checkpoint' if path.is_dir() else path.suffix[1:].upper()}"
            choices.append(label)
            options[label] = path
        self.quant_source_options = options
        self.quant_source_dropdown.set_model(Gtk.StringList.new(choices))
        selected = next((index for index, label in enumerate(options, start=1) if options[label] == current), 0)
        self.quant_source_dropdown.set_selected(selected)

    def _quant_source_changed(self, _dropdown: Gtk.DropDown, _pspec: object | None = None) -> None:
        self.quant_output_user_edited = False
        self._suggest_quant_output()

    def _quant_format_changed(self, _dropdown: Gtk.DropDown, _pspec: object | None = None) -> None:
        if not self.quant_output_user_edited:
            self._suggest_quant_output()

    def _suggest_quant_output(self) -> None:
        source = self._selected_quant_source()
        if not source or not self.quant_output_entry or not self.quant_format_dropdown:
            return
        selected = self.quant_format_dropdown.get_selected_item()
        quant_type = selected.get_string().split("·", 1)[-1].strip() if selected else "Q4_K_M"
        base_name = source.stem if source.is_file() else source.name
        suggested = source.parent / f"{base_name}-{quant_type}.gguf"
        self.quant_updating_output = True
        self.quant_output_entry.set_text(str(suggested))
        self.quant_updating_output = False

    def _quant_output_changed(self, _entry: Gtk.Entry) -> None:
        if not self.quant_updating_output:
            self.quant_output_user_edited = True

    def _choose_quant_output(self, _button: Gtk.Button) -> None:
        dialog = Gtk.FileDialog(title="Save quantized GGUF model")
        dialog.set_initial_name(Path(self.quant_output_entry.get_text()).name if self.quant_output_entry and self.quant_output_entry.get_text() else "quantized-Q4_K_M.gguf")
        dialog.save(self.window, None, self._quant_output_chosen)

    def _quant_output_chosen(self, dialog: Gtk.FileDialog, result: Gio.AsyncResult) -> None:
        try:
            file = dialog.save_finish(result)
        except GLib.Error as error:
            if "cancel" not in error.message.lower() and "dismiss" not in error.message.lower():
                self._set_quant_status(f"Could not choose output file: {error.message}")
            return
        if file and file.get_path() and self.quant_output_entry:
            path = Path(file.get_path())
            if path.suffix.lower() != ".gguf":
                path = path.with_suffix(".gguf")
            self.quant_output_entry.set_text(str(path))

    def _set_quant_status(self, message: str) -> None:
        if self.quant_status:
            self.quant_status.set_text(message)

    def _start_quantization(self, _button: Gtk.Button) -> None:
        if self.quant_process and self.quant_process.poll() is None:
            self._set_quant_status("A quantization job is already running.")
            return
        source = self._selected_quant_source()
        output_text = self.quant_output_entry.get_text().strip() if self.quant_output_entry else ""
        format_item = self.quant_format_dropdown.get_selected_item() if self.quant_format_dropdown else None
        quant_type = format_item.get_string().split("·", 1)[-1].strip() if format_item else ""
        python_path = self.training_python_entry.get_text().strip() if self.training_python_entry else sys.executable
        if not source:
            self._set_quant_status("Choose a local GGUF file or Hugging Face checkpoint first.")
            return
        if not output_text or Path(output_text).suffix.lower() != ".gguf":
            self._set_quant_status("Choose an output filename ending in .gguf.")
            return
        if Path(output_text).exists():
            self._set_quant_status("That output already exists. Choose a new filename to avoid overwriting it.")
            return
        if source.resolve() == Path(output_text).resolve():
            self._set_quant_status("Output must be separate from the source model.")
            return
        if source.is_dir() and (not (source / "config.json").is_file() or not self._is_hf_checkpoint(source)[1] or not self._is_hf_checkpoint(source)[2]):
            self._set_quant_status("Hugging Face conversion needs a checkpoint folder with config, tokenizer, and model weights.")
            return
        if not Path(python_path).is_file() or not os.access(python_path, os.X_OK):
            self._set_quant_status("Choose an executable Python from the environment containing Transformers and SentencePiece.")
            return
        run_root = Path.home() / ".local" / "share" / "megatherium" / "runs"
        run_dir = run_root / f"quant-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
        run_dir.mkdir(parents=True, exist_ok=False)
        config = {"source": str(source), "output": output_text, "quant_type": quant_type, "tool_dir": str(QUANT_TOOL_DIR), "python": python_path, "threads": self.quant_threads.get_value_as_int() if self.quant_threads else 8}
        config_path = run_dir / "quantization-config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        profile = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"), **config, "run_dir": str(run_dir), "status": "starting"}
        if not self._save_profile("quantization", profile):
            self._set_quant_status("Could not save the quantization profile; the job was not started.")
            if self.quant_start_button:
                self.quant_start_button.set_sensitive(True)
            return
        if self.quant_log:
            self.quant_log.get_buffer().set_text(f"Source: {source}\nOutput: {output_text}\nQuantization: {quant_type}\n")
        self._set_quant_status("Checking model, output space, converter, and selected Python environment…")
        if self.quant_start_button:
            self.quant_start_button.set_sensitive(False)
        if self.quant_stop_button:
            self.quant_stop_button.set_sensitive(True)
        worker = Path(__file__).resolve().parent / "quantization_worker.py"
        try:
            self.quant_process = subprocess.Popen([python_path, "-u", str(worker), "--config", str(config_path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        except OSError as error:
            self._quantization_finished(1, str(error))
            return

        process = self.quant_process
        def read_output() -> None:
            assert process and process.stdout is not None
            for raw_line in process.stdout:
                line = raw_line.rstrip()
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    message = line
                else:
                    kind = event.get("event", "worker")
                    message = f"[{kind}] " + (event.get("message") or event.get("error") or json.dumps({k: v for k, v in event.items() if k not in {"event", "time", "traceback"}}, ensure_ascii=False))
                    if event.get("traceback"):
                        message += "\n" + event["traceback"]
                GLib.idle_add(self._append_quant_log, message)
            return_code = process.wait()
            GLib.idle_add(self._quantization_finished, return_code, output_text)

        threading.Thread(target=read_output, daemon=True).start()

    def _append_quant_log(self, message: str) -> bool:
        if self.quant_log:
            buffer = self.quant_log.get_buffer()
            current = buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True)
            buffer.set_text((current + "\n" + message).strip())
        return GLib.SOURCE_REMOVE

    def _stop_quantization(self, _button: Gtk.Button) -> None:
        if self.quant_process and self.quant_process.poll() is None:
            self.quant_process.terminate()
            self._set_quant_status("Stop requested. The converter is shutting down; check the output file before retrying.")

    def _quantization_finished(self, return_code: int, output_path: str) -> bool:
        self.quant_process = None
        if self.quant_start_button:
            self.quant_start_button.set_sensitive(True)
        if self.quant_stop_button:
            self.quant_stop_button.set_sensitive(False)
        if return_code == 0:
            size = Path(output_path).stat().st_size if Path(output_path).is_file() else 0
            self._set_quant_status(f"Quantization complete · {self._format_bytes(size)} saved to {output_path}")
            self._append_quant_log(f"Completed: {output_path} · {self._format_bytes(size)}")
            self._toast("Quantized GGUF model saved")
        else:
            self._set_quant_status(f"Quantization stopped or failed. Review the job output above; exit status {return_code}.")
            self._append_quant_log(f"Quantizer exited with status {return_code}.")
            self._toast("Quantization failed or was stopped")
        return GLib.SOURCE_REMOVE

    def _save_quant_profile(self, _button: Gtk.Button, source: Gtk.DropDown, output: Gtk.DropDown) -> None:
        profile = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "source_model": source.get_selected_item().get_string(), "target_format": output.get_selected_item().get_string(), "status": "profile_only_converter_not_connected"}
        self._save_profile("quantization", profile)

    def _system_page(self) -> Gtk.Widget:
        page = self._page("Compatibility and runtime", "System profile", "Inspect the local workstation before choosing a training setup.")
        grid = Gtk.Grid(column_spacing=11, row_spacing=11)
        grid.set_column_homogeneous(True)
        self.system_cards = {}
        for i, (key, label) in enumerate((("cpu", "PROCESSOR"), ("memory", "SYSTEM MEMORY"), ("gpu", "ROCM AGENT"), ("rocm", "RUNTIME STATUS"))):
            card = self._metric(label, self.hardware[key], "Hardware probe has not run")
            self.system_cards[key] = card
            grid.attach(card, i % 2, i // 2, 1, 1)
        page.append(grid)
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        row.add_css_class("card")
        row.set_margin_top(3)
        env = Gtk.Label(label=f"Python {platform.python_version()}  ·  {platform.system()} {platform.release()}", xalign=0)
        env.add_css_class("muted")
        env.set_hexpand(True)
        row.append(env)
        probe = Gtk.Button(label="Probe local hardware")
        probe.add_css_class("primary")
        probe.connect("clicked", self._probe_hardware)
        row.append(probe)
        page.append(row)
        note = Gtk.Label(label="ROCm and gfx900 compatibility vary by driver, ROCm release, kernel and framework build. Megatherium reports what local tools expose; it cannot guarantee that every training stack supports a device.", xalign=0, wrap=True)
        note.add_css_class("warning")
        page.append(note)
        return page

    def _probe_hardware(self, _button: Gtk.Button) -> None:
        self._toast("Checking local CPU, memory and ROCm tools…")

        def work() -> None:
            info = detect_hardware()
            GLib.idle_add(self._hardware_ready, info)

        threading.Thread(target=work, daemon=True).start()

    def _hardware_ready(self, info: dict[str, str]) -> bool:
        self.hardware = info
        if self.system_cards:
            for key, card in self.system_cards.items():
                self._set_metric(card, info[key], "Detected locally")
        if hasattr(self, "metric_values"):
            self._set_metric(self.metric_values[0], info["gpu"], info["rocm"])
            self._set_metric(self.metric_values[1], info["memory"], info["cpu"])
        self._toast("Local hardware probe complete")
        return GLib.SOURCE_REMOVE

    def _set_metric(self, card: Gtk.Box, value: str, foot: str) -> None:
        children = card.get_first_child()
        if children:
            children = children.get_next_sibling()
        if children:
            children.set_label(value)
            children.set_ellipsize(Pango.EllipsizeMode.END)
        if children:
            children = children.get_next_sibling()
        if children:
            children.set_label(foot)
            children.set_ellipsize(Pango.EllipsizeMode.END)

    def _save_profile(self, kind: str, data: dict[str, object]) -> bool:
        try:
            directory = CONFIG_DIR / "profiles" / kind
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.json"
            path.write_text(json.dumps(data, indent=2) + "\n")
            self._toast(f"Saved local profile: {path.name}")
            return True
        except OSError as error:
            self._toast(f"Could not save profile: {error}")
            return False

    def _navigate(self, _button: Gtk.Button, target: str) -> None:
        if self.stack:
            self.stack.set_visible_child_name(target)
        if target == "Quantization":
            self._refresh_quant_source_dropdown()
        if target == "Models" and not self.ollama_request_active and time.monotonic() - self.ollama_last_refresh >= 8:
            self._refresh_ollama_models()
        for name, button in self.nav_buttons.items():
            if name == target:
                button.add_css_class("active")
            else:
                button.remove_css_class("active")

    def _toast(self, message: str) -> None:
        if not self.window:
            return
        dialog = Gtk.AlertDialog(message=message)
        dialog.show(self.window)


def main() -> int:
    return Megatherium().run(None)


if __name__ == "__main__":
    raise SystemExit(main())
