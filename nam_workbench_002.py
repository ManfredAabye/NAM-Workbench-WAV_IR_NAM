#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NAM / WAV / IR Workbench
Python 3.13, ttkbootstrap

Wichtig:
- NAM-Dateien werden als JSON gelesen und strukturell geprueft.
- Eine NAM-Zufallsvariante benoetigt eine vorhandene NAM-Vorlage.
- Die Mutation behaelt Architektur, Config und Anzahl der Gewichte bei.
- Eine erfolgreiche JSON-Pruefung ist KEIN Ersatz fuer den offiziellen
  NeuralAmpModelerCore-Loader. Mutierte Gewichte koennen klanglich unbrauchbar
  sein. Dieses Programm fuehrt selbst keine echte NAM-Netzwerk-Inferenz aus.
"""

from __future__ import annotations

import copy
import json
import math
import os
import threading
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
import ttkbootstrap as ttk
from ttkbootstrap.constants import * # type: ignore

from scipy.io import wavfile
from scipy.signal import fftconvolve, butter, sosfilt


APP_TITLE = "NAM Workbench - WAV / IR / NAM"
DEFAULT_SAMPLE_RATE = 48000


def finite_float_list(values, label: str) -> np.ndarray:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{label}: Es wurde keine nicht-leere Gewichtsliste gefunden.")
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: Gewichte enthalten keine Zahlen.") from exc
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label}: Gewichte muessen eine eindimensionale Liste endlicher Zahlen sein.")
    if np.max(np.abs(arr)) > np.finfo(np.float32).max:
        raise ValueError(f"{label}: Mindestens ein Gewicht ist ausserhalb des float32-Bereichs.")
    return arr


def inspect_nam_document(doc: object) -> dict:
    """Prueft das JSON-Grundgeruest, nicht die Architektursemantik des NAM-Core."""

    if not isinstance(doc, dict):
        raise ValueError(
            "Die oberste NAM-Struktur muss ein JSON-Objekt sein."
        )

    required = ("version", "architecture", "config")

    missing = [key for key in required if key not in doc]

    if missing:
        raise ValueError(
            "Fehlende Pflichtfelder: " + ", ".join(missing)
        )

    if not isinstance(doc["version"], str):
        raise ValueError(
            "'version' muss eine Zeichenkette sein."
        )

    if not isinstance(doc["architecture"], str):
        raise ValueError(
            "'architecture' muss eine Zeichenkette sein."
        )

    if not isinstance(doc["config"], dict):
        raise ValueError(
            "'config' muss ein JSON-Objekt sein."
        )

    sample_rate = doc.get("sample_rate")

    leaves = []

    def walk(node: dict, path: str = "root") -> None:

        if not isinstance(node, dict):
            raise ValueError(f"{path} ist kein Objekt.")

        arch = node.get("architecture")

        #
        # Sequential
        #
        if arch == "Sequential":

            models = node.get("config", {}).get("models")

            if not isinstance(models, list) or not models:
                raise ValueError(
                    f"{path}: Sequential benötigt config.models als nicht-leere Liste."
                )

            for i, child in enumerate(models):

                if not isinstance(child, dict):
                    raise ValueError(
                        f"{path}.config.models[{i}] ist kein Objekt."
                    )

                walk(
                    child,
                    f"{path}.config.models[{i}]"
                )

            return

        #
        # SlimmableContainer / submodels
        #
        submodels = node.get("config", {}).get("submodels")

        if isinstance(submodels, list) and len(submodels) > 0:

            for i, sm in enumerate(submodels):

                if not isinstance(sm, dict):
                    raise ValueError(
                        f"{path}.config.submodels[{i}] ist kein Objekt."
                    )

                model = sm.get("model")

                if not isinstance(model, dict):
                    raise ValueError(
                        f"{path}.config.submodels[{i}].model ist kein Objekt."
                    )

                walk(
                    model,
                    f"{path}.config.submodels[{i}].model"
                )

            return

        #
        # Leaf-Modell
        #
        weights = finite_float_list(
            node.get("weights"),
            f"{path}.weights"
        )

        leaves.append(
            (
                path,
                arch,
                len(weights)
            )
        )

    walk(doc)

    return {
        "version": doc["version"],
        "architecture": doc["architecture"],
        "sample_rate": sample_rate,
        "leaf_models": leaves,
        "total_weights": sum(item[2] for item in leaves),
    }


def inspect_nam_document_NEW_DEFEKT(doc: object) -> dict:
    """Prueft das JSON-Grundgeruest, nicht die Architektursemantik des NAM-Core."""

    if not isinstance(doc, dict):
        raise ValueError(
            "Die oberste NAM-Struktur muss ein JSON-Objekt sein."
        )

    sample_rate = doc.get("sample_rate")

    leaves = []

    def walk(node: dict, path: str = "root") -> None:

        if not isinstance(node, dict):
            raise ValueError(f"{path} ist kein Objekt.")

        arch = node.get("architecture")

        # Sequential
        if arch == "Sequential":

            models = node.get("config", {}).get("models")

            if not isinstance(models, list) or not models:
                raise ValueError(
                    f"{path}: Sequential benoetigt config.models als nicht-leere Liste."
                )

            for i, child in enumerate(models):
                walk(
                    child,
                    f"{path}.config.models[{i}]"
                )

            return

        # SlimmableContainer / Submodels
        submodels = node.get("config", {}).get("submodels")

        if isinstance(submodels, list) and submodels:

            for i, sm in enumerate(submodels):

                if not isinstance(sm, dict):
                    raise ValueError(
                        f"{path}.config.submodels[{i}] ist kein Objekt."
                    )

                model = sm.get("model")

                if not isinstance(model, dict):
                    raise ValueError(
                        f"{path}.config.submodels[{i}].model ist kein Objekt."
                    )

                walk(
                    model,
                    f"{path}.config.submodels[{i}].model"
                )

            return

        # Leaf-Modell
        weights = finite_float_list(
            node.get("weights"),
            f"{path}.weights"
        )

        leaves.append(
            (
                path,
                arch,
                len(weights)
            )
        )

    walk(doc)

    return {
        "version": doc.get("version", "unbekannt"),
        "architecture": doc.get("architecture", "unbekannt"),
        "sample_rate": sample_rate,
        "leaf_models": leaves,
        "total_weights": sum(item[2] for item in leaves),
    }


def inspect_nam_document_OLD(doc: object) -> dict:
    """Prueft das JSON-Grundgeruest, nicht die Architektursemantik des NAM-Core."""
    if not isinstance(doc, dict):
        raise ValueError("Die oberste NAM-Struktur muss ein JSON-Objekt sein.")

    required = ("version", "architecture", "config", "weights")
    missing = [key for key in required if key not in doc]
    if missing:
        raise ValueError("Fehlende Pflichtfelder: " + ", ".join(missing))

    if not isinstance(doc["version"], str):
        raise ValueError("'version' muss eine Zeichenkette sein.")
    if not isinstance(doc["architecture"], str) or not doc["architecture"]:
        raise ValueError("'architecture' muss eine nicht-leere Zeichenkette sein.")
    if not isinstance(doc["config"], dict):
        raise ValueError("'config' muss ein JSON-Objekt sein.")
    if not isinstance(doc["weights"], list):
        raise ValueError("'weights' muss eine Liste sein.")

    sample_rate = doc.get("sample_rate")
    if sample_rate is not None and (
        not isinstance(sample_rate, (int, float)) or sample_rate <= 0
    ):
        raise ValueError("'sample_rate' muss groesser als 0 sein.")

    if "metadata" in doc and not isinstance(doc["metadata"], dict):
        raise ValueError("'metadata' muss ein JSON-Objekt sein.")

    leaves = []

    def walk(node: dict, path: str = "root") -> None:
        arch = node.get("architecture")
        if arch == "Sequential":
            models = node.get("config", {}).get("models")
            if not isinstance(models, list) or not models:
                raise ValueError(f"{path}: Sequential benoetigt config.models als nicht-leere Liste.")
            for i, child in enumerate(models):
                if not isinstance(child, dict):
                    raise ValueError(f"{path}.config.models[{i}] ist kein Objekt.")
                for key in required:
                    if key not in child:
                        raise ValueError(f"{path}.config.models[{i}]: Feld '{key}' fehlt.")
                walk(child, f"{path}.config.models[{i}]")
        else:
            weights = finite_float_list(node.get("weights"), f"{path}.weights")
            leaves.append((path, arch, len(weights)))

    walk(doc)
    return {
        "version": doc["version"],
        "architecture": doc["architecture"],
        "sample_rate": sample_rate,
        "leaf_models": leaves,
        "total_weights": sum(item[2] for item in leaves),
    }


def remove_weight_hashes(node: dict) -> None:
    node.pop("weights_hash", None)
    if node.get("architecture") == "Sequential":
        for child in node.get("config", {}).get("models", []):
            if isinstance(child, dict):
                remove_weight_hashes(child)


def mutate_nam_document(
    source: dict,
    strength: float,
    mode: str,
    new_name: str
) -> tuple[dict, dict]:

    result = copy.deepcopy(source)

    rng = np.random.default_rng()

    changed = []

    def walk(node: dict, path: str = "root") -> None:

        arch = node.get("architecture")

        # Sequential
        if arch == "Sequential":

            for i, child in enumerate(
                node.get("config", {}).get("models", [])
            ):
                walk(
                    child,
                    f"{path}.config.models[{i}]"
                )

            return

        # SlimmableContainer
        submodels = node.get("config", {}).get("submodels")

        if isinstance(submodels, list) and submodels:

            for i, sm in enumerate(submodels):

                model = sm.get("model")

                if isinstance(model, dict):

                    walk(
                        model,
                        f"{path}.config.submodels[{i}].model"
                    )

            return

        # Leaf-Weichte mutieren
        original = finite_float_list(
            node.get("weights"),
            f"{path}.weights"
        )

        scale = float(
            np.sqrt(np.mean(np.square(original)))
        )

        if not math.isfinite(scale) or scale < 1e-12:
            scale = 1.0

        if mode == "Zufallsvariante":

            factors = rng.uniform(
                1.0 - strength,
                1.0 + strength,
                size=original.shape
            )

            noise = rng.normal(
                0.0,
                strength * 0.5 * scale,
                size=original.shape
            )

            mutated = original * factors + noise

        else:

            noise = rng.normal(
                0.0,
                strength * scale,
                size=original.shape
            )

            mutated = original + noise

        mutated = np.clip(
            mutated,
            -np.finfo(np.float32).max,
            np.finfo(np.float32).max
        )

        node["weights"] = (
            mutated
            .astype(np.float32)
            .astype(float)
            .tolist()
        )

        changed.append(
            {
                "path": path,
                "count": int(original.size),
                "scale": scale
            }
        )

    walk(result)

    remove_weight_hashes(result)

    metadata = result.setdefault(
        "metadata",
        {}
    )

    if not isinstance(metadata, dict):
        metadata = {}
        result["metadata"] = metadata

    metadata["name"] = new_name

    metadata["description"] = (
        "Experimentelle Gewichts-Mutation einer bestehenden "
        "NAM-Vorlage. Kein neu trainiertes Modell."
    )

    return result, {
        "leaf_count": len(changed),
        "weight_count": sum(x["count"] for x in changed),
        "leaves": changed,
    }


def mutate_nam_document_OLD(source: dict, strength: float, mode: str, new_name: str) -> tuple[dict, dict]:
    """Mutiert Blattgewichte; Architektur, Config und Gewichtsanzahl bleiben erhalten."""
    result = copy.deepcopy(source)
    rng = np.random.default_rng()
    changed = []

    def walk(node: dict, path: str = "root") -> None:
        if node.get("architecture") == "Sequential":
            for i, child in enumerate(node.get("config", {}).get("models", [])):
                walk(child, f"{path}.models[{i}]")
            return

        original = finite_float_list(node.get("weights"), f"{path}.weights")
        scale = float(np.sqrt(np.mean(np.square(original))))
        if not math.isfinite(scale) or scale < 1e-12:
            scale = 1.0

        if mode == "Zufallsvariante":
            # Zusaetzlich zur additiven Stoerung wird jedes Gewicht leicht
            # individuell skaliert. Das ist weiterhin keine Neutrainierung.
            factors = rng.uniform(1.0 - strength, 1.0 + strength, size=original.shape)
            noise = rng.normal(0.0, strength * 0.5 * scale, size=original.shape)
            mutated = original * factors + noise
        else:
            # Kleine additive Aenderung fuer moeglichst behutsame Experimente.
            noise = rng.normal(0.0, strength * scale, size=original.shape)
            mutated = original + noise

        mutated = np.clip(mutated, -np.finfo(np.float32).max, np.finfo(np.float32).max)
        node["weights"] = mutated.astype(np.float32).astype(float).tolist()
        changed.append({"path": path, "count": int(original.size), "scale": scale})

    walk(result)
    remove_weight_hashes(result)

    metadata = result.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
        result["metadata"] = metadata
    metadata["name"] = new_name
    metadata["description"] = (
        "Experimentelle Gewichts-Mutation einer bestehenden NAM-Vorlage. "
        "Kein neu trainiertes Modell; Klang und Ladeverhalten muessen geprueft werden."
    )

    return result, {
        "leaf_count": len(changed),
        "weight_count": sum(item["count"] for item in changed),
        "leaves": changed,
    }


def write_float_wav(path: Path, sample_rate: int, audio: np.ndarray) -> None:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1.0:
            audio = audio / peak * 0.98
    else:
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1.0:
            audio = audio / peak * 0.98
    wavfile.write(str(path), sample_rate, audio)


def make_test_signal(sample_rate: int, duration: float, kind: str = "Riff") -> np.ndarray:
    count = max(1, int(sample_rate * duration))
    t = np.arange(count, dtype=np.float64) / sample_rate

    if kind == "Impuls":
        signal = np.zeros(count, dtype=np.float64)
        signal[0] = 0.8
        return signal.astype(np.float32)

    if kind == "Sweep":
        f0, f1 = 40.0, min(16000.0, sample_rate * 0.45)
        k = math.log(f1 / f0) / max(duration, 1e-6)
        phase = 2.0 * np.pi * f0 * (np.exp(k * t) - 1.0) / k
        signal = 0.55 * np.sin(phase)
    else:
        notes = (82.41, 82.41, 110.0, 98.0, 73.42, 82.41)
        signal = np.zeros(count, dtype=np.float64)
        segment = max(1, count // len(notes))
        for index, freq in enumerate(notes):
            start = index * segment
            end = count if index == len(notes) - 1 else min(count, start + segment)
            local_t = np.arange(end - start, dtype=np.float64) / sample_rate
            tone = (
                np.sin(2 * np.pi * freq * local_t)
                + 0.45 * np.sin(2 * np.pi * freq * 1.498 * local_t)
                + 0.22 * np.sin(2 * np.pi * freq * 2.0 * local_t)
            )
            envelope = np.exp(-3.0 * local_t)
            fade_len = min(len(tone) // 3, int(0.008 * sample_rate))
            if fade_len > 1:
                envelope[:fade_len] *= np.linspace(0, 1, fade_len)
                envelope[-fade_len:] *= np.linspace(1, 0, fade_len)
            signal[start:end] = tone * envelope

    fade = min(count // 4, int(0.02 * sample_rate))
    if fade > 1:
        signal[:fade] *= np.linspace(0, 1, fade)
        signal[-fade:] *= np.linspace(1, 0, fade)
    peak = np.max(np.abs(signal))
    if peak:
        signal = signal / peak * 0.7
    return signal.astype(np.float32)


def make_random_ir(sample_rate: int, milliseconds: int, character: str) -> np.ndarray:
    count = max(16, int(sample_rate * milliseconds / 1000))
    rng = np.random.default_rng()
    noise = rng.normal(0.0, 1.0, count)

    # Unterschiedliche Abklingzeiten fuer grobe Cabinet-Charaktere.
    decay_seconds = {"Tight": 0.045, "Balanced": 0.085, "Roomy": 0.16}.get(character, 0.085)
    t = np.arange(count) / sample_rate
    envelope = np.exp(-t / decay_seconds)
    ir = noise * envelope

    # Ein einfacher Tiefpass formt die zufaellige Antwort; kein gemessenes Cabinet.
    cutoff = {"Tight": 9000.0, "Balanced": 6500.0, "Roomy": 4800.0}.get(character, 6500.0)
    cutoff = min(cutoff, sample_rate * 0.45)
    sos = butter(3, cutoff, btype="lowpass", fs=sample_rate, output="sos")
    ir = sosfilt(sos, ir)

    # Kleiner Direktanteil am Anfang und Normalisierung.
    ir[0] += 1.0
    peak = float(np.max(np.abs(ir)))
    if peak > 0:
        ir = ir / peak * 0.85
    return ir.astype(np.float32)


class NAMWorkbench(ttk.Window):
    def __init__(self):
        super().__init__(themename="cyborg")
        self.title(APP_TITLE)
        self.geometry("1280x1800")
        self.minsize(900, 700)

        self.output_dir = Path.cwd()
        self.template_path: Path | None = None
        self.template_doc: dict | None = None
        self.last_wav: np.ndarray | None = None
        self.last_ir: np.ndarray | None = None
        self.last_preview: np.ndarray | None = None
        self.audio_available = False
        self.sd = None
        self._load_audio_backend()

        self._build_ui()
        self.log("Bereit. Eine NAM-Zufallsvariante benoetigt eine vorhandene .nam-Vorlage.")
        self.log("Hinweis: JSON-Pruefung ist keine vollstaendige Core-/Plugin-Validierung.")

    def _load_audio_backend(self):
        try:
            import sounddevice as sd
            self.sd = sd
            self.audio_available = True
        except Exception:
            self.audio_available = False

    def _build_ui(self):
        root = ttk.Frame(self, padding=14)
        root.pack(fill=BOTH, expand=YES)

        ttk.Label(root, text="NAM Workbench", font=("Segoe UI", 21, "bold"), bootstyle="info").pack(anchor=W)
        ttk.Label(
            root,
            text="NAM-Vorlagen pruefen und mutieren | Test-WAVs und experimentelle IRs erzeugen",
            bootstyle="secondary",
        ).pack(anchor=W, pady=(0, 10))

        top = ttk.Frame(root)
        top.pack(fill=X, pady=(0, 8))
        self.folder_label = ttk.Label(top, text=f"Ausgabe: {self.output_dir}", width=90)
        self.folder_label.pack(side=LEFT, fill=X, expand=YES)
        ttk.Button(top, text="Ausgabeordner...", command=self.choose_output).pack(side=RIGHT)

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=BOTH, expand=YES)

        self.nam_tab = ttk.Frame(self.notebook, padding=12)
        self.audio_tab = ttk.Frame(self.notebook, padding=12)
        self.about_tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(self.nam_tab, text="NAM analysieren / mutieren")
        self.notebook.add(self.audio_tab, text="WAV / IR Werkzeuge")
        self.notebook.add(self.about_tab, text="Hinweise")

        self._build_nam_tab()
        self._build_audio_tab()
        self._build_about_tab()

        log_frame = ttk.Labelframe(root, text="Protokoll", padding=8)
        log_frame.pack(fill=BOTH, pady=(10, 0))
        self.log_box = ttk.Text(log_frame, height=8, wrap="word")
        self.log_box.pack(fill=BOTH, expand=YES)

    def _build_nam_tab(self):
        frame = self.nam_tab
        source = ttk.Labelframe(frame, text="NAM-Vorlage", padding=10)
        source.pack(fill=X, pady=(0, 10))

        row = ttk.Frame(source)
        row.pack(fill=X)
        self.template_label = ttk.Label(row, text="Keine Vorlage geladen", bootstyle="warning")
        self.template_label.pack(side=LEFT, fill=X, expand=YES)
        ttk.Button(row, text=".nam laden...", command=self.load_template).pack(side=RIGHT)

        self.nam_info = ttk.Text(source, height=8, wrap="word")
        self.nam_info.pack(fill=X, pady=(8, 0))
        self.nam_info.insert("1.0", "Lade eine .nam-Datei, um Version, Architektur, Sample-Rate und Gewichtsanzahl zu sehen.")
        self.nam_info.configure(state="disabled")

        mutation = ttk.Labelframe(frame, text="Zufallsvariante / Mutation", padding=10)
        mutation.pack(fill=X, pady=(0, 10))

        ttk.Label(mutation, text="Modus:").grid(row=0, column=0, sticky=W, pady=5)
        self.mode_var = ttk.StringVar(value="Sanfte Mutation")
        ttk.Combobox(
            mutation, textvariable=self.mode_var, state="readonly",
            values=("Sanfte Mutation", "Zufallsvariante"), width=22
        ).grid(row=0, column=1, sticky=W, padx=8)

        ttk.Label(mutation, text="Mutationsstaerke:").grid(row=1, column=0, sticky=W, pady=5)
        self.strength_var = ttk.DoubleVar(value=0.03)
        ttk.Scale(
            mutation, from_=0.001, to=0.50, variable=self.strength_var,
            orient=HORIZONTAL, length=300
        ).grid(row=1, column=1, sticky=W, padx=8)
        self.strength_label = ttk.Label(mutation, text="0.030")
        self.strength_label.grid(row=1, column=2, sticky=W)
        self.strength_var.trace_add("write", lambda *_: self.strength_label.configure(text=f"{self.strength_var.get():.3f}"))

        ttk.Label(mutation, text="Anzahl Varianten:").grid(row=2, column=0, sticky=W, pady=5)
        self.count_var = ttk.IntVar(value=1)
        ttk.Spinbox(mutation, from_=1, to=50, textvariable=self.count_var, width=8).grid(row=2, column=1, sticky=W, padx=8)

        self.rename_var = ttk.StringVar(value="NAM Experimental Variant")
        ttk.Label(mutation, text="Namensbasis:").grid(row=3, column=0, sticky=W, pady=5)
        ttk.Entry(mutation, textvariable=self.rename_var, width=42).grid(row=3, column=1, columnspan=2, sticky=W, padx=8)

        ttk.Button(
            mutation, text="Varianten erzeugen und speichern",
            bootstyle="success", command=self.create_variants
        ).grid(row=4, column=0, columnspan=3, sticky=EW, pady=(10, 0))

        note = (
            "Wichtig: Die Gewichtsanzahl und Architektur-Konfiguration bleiben erhalten. "
            "Die Mutation kann den Klang stark verschlechtern. Eine syntaktisch korrekte Datei "
            "ist nicht automatisch von jeder NAM-Version ladbar."
        )
        ttk.Label(frame, text=note, wraplength=850, bootstyle="warning").pack(anchor=W)

    def _build_audio_tab(self):
        frame = self.audio_tab
        wav_box = ttk.Labelframe(frame, text="Test-WAV erzeugen", padding=10)
        wav_box.pack(fill=X, pady=(0, 10))

        ttk.Label(wav_box, text="Dauer (Sekunden):").grid(row=0, column=0, sticky=W, pady=5)
        self.duration_var = ttk.DoubleVar(value=3.0)
        ttk.Spinbox(wav_box, from_=0.25, to=30.0, increment=0.25, textvariable=self.duration_var, width=9).grid(row=0, column=1, sticky=W, padx=8)
        ttk.Label(wav_box, text="Signal:").grid(row=0, column=2, sticky=W, padx=(20, 0))
        self.signal_var = ttk.StringVar(value="Riff")
        ttk.Combobox(wav_box, textvariable=self.signal_var, state="readonly", values=("Riff", "Sweep", "Impuls"), width=12).grid(row=0, column=3, sticky=W, padx=8)
        ttk.Button(wav_box, text="WAV erzeugen", bootstyle="success", command=self.generate_wav).grid(row=1, column=0, columnspan=2, sticky=EW, pady=(8, 0))

        ir_box = ttk.Labelframe(frame, text="Experimentelle Cabinet-IR erzeugen", padding=10)
        ir_box.pack(fill=X, pady=(0, 10))
        ttk.Label(ir_box, text="Laenge (ms):").grid(row=0, column=0, sticky=W, pady=5)
        self.ir_ms_var = ttk.IntVar(value=120)
        ttk.Spinbox(ir_box, from_=20, to=500, increment=10, textvariable=self.ir_ms_var, width=9).grid(row=0, column=1, sticky=W, padx=8)
        ttk.Label(ir_box, text="Charakter:").grid(row=0, column=2, sticky=W, padx=(20, 0))
        self.ir_character_var = ttk.StringVar(value="Balanced")
        ttk.Combobox(ir_box, textvariable=self.ir_character_var, state="readonly", values=("Tight", "Balanced", "Roomy"), width=12).grid(row=0, column=3, sticky=W, padx=8)
        ttk.Button(ir_box, text="IR erzeugen", bootstyle="success", command=self.generate_ir).grid(row=1, column=0, columnspan=2, sticky=EW, pady=(8, 0))

        play_box = ttk.Labelframe(frame, text="Audio-Vorschau", padding=10)
        play_box.pack(fill=X, pady=(0, 10))
        ttk.Button(play_box, text="Letzte WAV abspielen", command=self.play_wav).pack(side=LEFT, padx=4)
        ttk.Button(play_box, text="IR-Testsignal durch IR", command=self.preview_ir).pack(side=LEFT, padx=4)
        ttk.Button(play_box, text="Stop", bootstyle="danger-outline", command=self.stop_audio).pack(side=LEFT, padx=4)

        ttk.Label(
            frame,
            text="Die IRs sind synthetische Test-Impulsantworten und keine echten Lautsprecher-/Mikrofon-Messungen. "
                 "Die Vorschau verarbeitet WAV/IR, aber fuehrt kein NAM-Neuronales-Netz aus.",
            wraplength=850, bootstyle="warning"
        ).pack(anchor=W)

    def _build_about_tab(self):
        text = (
            "NAM Workbench\n\n"
            "Diese Anwendung kann:\n"
            "• .nam-Dateien als JSON einlesen und grundlegende Pflichtfelder pruefen.\n"
            "• Architektur, Sample-Rate und Anzahl der Blatt-Gewichte anzeigen.\n"
            "• Vorhandene Gewichte experimentell mutieren, ohne Config oder Gewichtsanzahl zu aendern.\n"
            "• Test-WAVs und synthetische IR-WAVs mit 48 kHz erzeugen.\n"
            "• WAV- und IR-Testsignale ueber sounddevice wiedergeben.\n\n"
            "Grenzen:\n"
            "• Ohne Vorlage wird keine eigenstaendige, sinnvoll trainierte NAM-Datei erfunden.\n"
            "• Eine Mutation ist kein Training und kann ein Modell klanglich unbrauchbar machen.\n"
            "• Die interne Pruefung ersetzt nicht validate_nam_file() aus NeuralAmpModelerCore.\n"
            "• Die Anwendung enthaelt keinen NAM-DSP-Interpreter. Fuer echtes Abhoeren eines NAM-Modells "
            "wird NeuralAmpModelerPlugin oder eine andere Core-basierte Laufzeit benoetigt.\n\n"
            "Empfohlener Workflow:\n"
            "1. Eine funktionierende .nam-Datei als Vorlage laden.\n"
            "2. Zunaechst eine geringe Mutationsstaerke (z. B. 0.005 bis 0.03) verwenden.\n"
            "3. Varianten getrennt speichern und in Neural Amp Modeler testen.\n"
            "4. Originaldatei immer unveraendert behalten."
        )
        box = ttk.Text(self.about_tab, wrap="word")
        box.pack(fill=BOTH, expand=YES)
        box.insert("1.0", text)
        box.configure(state="disabled")

    def log(self, message: str):
        if not hasattr(self, "log_box"):
            return
        self.log_box.insert(END, f"[{__import__('time').strftime('%H:%M:%S')}] {message}\n")
        self.log_box.see(END)

    def choose_output(self):
        selected = filedialog.askdirectory(initialdir=str(self.output_dir))
        if selected:
            self.output_dir = Path(selected)
            self.folder_label.configure(text=f"Ausgabe: {self.output_dir}")
            self.log(f"Ausgabeordner: {self.output_dir}")

    def load_template(self):
        filename = filedialog.askopenfilename(
            title="NAM-Vorlage laden",
            filetypes=[("NAM-Dateien", "*.nam"), ("JSON-Dateien", "*.json"), ("Alle Dateien", "*.*")]
        )
        if not filename:
            return
        path = Path(filename)
        try:
            with path.open("r", encoding="utf-8-sig") as handle:
                document = json.load(handle)
            info = inspect_nam_document(document)
        except Exception as exc:
            messagebox.showerror("NAM-Datei ungueltig", str(exc))
            self.log(f"Fehler beim Laden: {exc}")
            return

        self.template_path = path
        self.template_doc = document
        self.template_label.configure(text=str(path), bootstyle="success")
        lines = [
            f"Datei: {path.name}",
            f"Version: {info['version']}",
            f"Architektur: {info['architecture']}",
            f"Sample-Rate: {info['sample_rate'] or 'nicht angegeben'}",
            f"Blattmodelle: {info['leaf_models'].__len__()}",
            f"Gewichte gesamt: {info['total_weights']:,}",
            "",
            "Blattmodelle:"
        ]
        lines.extend(f"  {p} | {a} | {n:,} Gewichte" for p, a, n in info["leaf_models"])
        self.nam_info.configure(state="normal")
        self.nam_info.delete("1.0", END)
        self.nam_info.insert("1.0", "\n".join(lines))
        self.nam_info.configure(state="disabled")
        self.log(f"Vorlage geladen und JSON-Grundstruktur geprueft: {path.name}")
        self.log("Hinweis: Architektur-/Gewichtszuordnung wurde nicht durch den NAM-Core validiert.")

    def create_variants(self):
        if self.template_doc is None or self.template_path is None:
            messagebox.showwarning(
                "Vorlage erforderlich",
                "Eine eigenstaendige, sinnvoll trainierte NAM-Datei kann nicht aus beliebigen Zufallszahlen erzeugt werden.\n\n"
                "Bitte lade zuerst eine funktionierende .nam-Datei. Daraus werden experimentelle Zufallsvarianten erstellt."
            )
            return
        try:
            count = int(self.count_var.get())
            strength = float(self.strength_var.get())
            if not 1 <= count <= 50:
                raise ValueError("Die Anzahl muss zwischen 1 und 50 liegen.")
            if not 0.001 <= strength <= 0.50:
                raise ValueError("Die Mutationsstaerke liegt ausserhalb des erlaubten Bereichs.")
            inspect_nam_document(self.template_doc)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            base = self.rename_var.get().strip() or "NAM Variant"
            mode = self.mode_var.get()
            safe_base = "".join(c if c.isalnum() or c in "-_ " else "_" for c in base).strip().replace(" ", "_")
            for index in range(1, count + 1):
                name = f"{base} {index:02d}"
                mutated, stats = mutate_nam_document(self.template_doc, strength, mode, name)
                inspect_nam_document(mutated)
                output = self.output_dir / f"{safe_base}_{index:02d}.nam"
                with output.open("w", encoding="utf-8", newline="\n") as handle:
                    json.dump(mutated, handle, ensure_ascii=False, indent=2, allow_nan=False)
                    handle.write("\n")
                self.log(
                    f"Gespeichert: {output.name} | {stats['weight_count']:,} Gewichte | "
                    f"Staerke {strength:.3f}"
                )
            messagebox.showinfo("Fertig", f"{count} NAM-Variante(n) wurden gespeichert.\n\n"
                                  "Bitte anschliessend mit dem offiziellen NAM-Player/Core testen.")
        except Exception as exc:
            messagebox.showerror("Fehler", str(exc))
            self.log(f"Mutationsfehler: {exc}")

    def generate_wav(self):
        try:
            duration = float(self.duration_var.get())
            if not 0.1 <= duration <= 60:
                raise ValueError("Die Dauer muss zwischen 0,1 und 60 Sekunden liegen.")
            signal = make_test_signal(DEFAULT_SAMPLE_RATE, duration, self.signal_var.get())
            self.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.output_dir / "nam_workbench_test.wav"
            write_float_wav(path, DEFAULT_SAMPLE_RATE, signal)
            self.last_wav = signal
            self.log(f"Test-WAV gespeichert: {path.name} ({duration:.2f} s, 48 kHz, float32)")
        except Exception as exc:
            messagebox.showerror("WAV-Fehler", str(exc))

    def generate_ir(self):
        try:
            milliseconds = int(self.ir_ms_var.get())
            if not 20 <= milliseconds <= 500:
                raise ValueError("IR-Laenge muss zwischen 20 und 500 ms liegen.")
            ir = make_random_ir(DEFAULT_SAMPLE_RATE, milliseconds, self.ir_character_var.get())
            self.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.output_dir / "nam_workbench_experimental_ir.wav"
            write_float_wav(path, DEFAULT_SAMPLE_RATE, ir)
            self.last_ir = ir
            self.log(f"Experimentelle IR gespeichert: {path.name} ({milliseconds} ms, 48 kHz)")
        except Exception as exc:
            messagebox.showerror("IR-Fehler", str(exc))

    def _play(self, audio: np.ndarray):
        if not self.audio_available:
            messagebox.showwarning("Audio nicht verfuegbar", "Installiere sounddevice und PortAudio:\n\npython -m pip install sounddevice")
            return
        try:
            self.sd.stop()
            self.sd.play(np.asarray(audio, dtype=np.float32), DEFAULT_SAMPLE_RATE)
        except Exception as exc:
            messagebox.showerror("Audiofehler", str(exc))
            self.log(f"Audiofehler: {exc}")

    def play_wav(self):
        if self.last_wav is None:
            self.generate_wav()
        if self.last_wav is not None:
            self._play(self.last_wav * 0.7)
            self.log("Test-WAV wird wiedergegeben.")

    def preview_ir(self):
        if self.last_ir is None:
            self.generate_ir()
        if self.last_ir is None:
            return
        riff = make_test_signal(DEFAULT_SAMPLE_RATE, 2.5, "Riff")
        rendered = fftconvolve(riff, self.last_ir, mode="full")
        peak = float(np.max(np.abs(rendered)))
        if peak > 0:
            rendered = rendered / peak * 0.65
        self.last_preview = rendered.astype(np.float32)
        self._play(self.last_preview)
        self.log("IR-Test: synthetisches Riff wurde mit der erzeugten IR gefaltet (kein NAM-Modell beteiligt).")

    def stop_audio(self):
        if self.audio_available:
            try:
                self.sd.stop()
                self.log("Audio-Wiedergabe gestoppt.")
            except Exception as exc:
                self.log(f"Stop-Fehler: {exc}")


def main():
    app = NAMWorkbench()
    app.mainloop()


if __name__ == "__main__":
    main()
