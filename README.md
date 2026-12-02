# NAM Workbench - WAV / IR / NAM

NAM Workbench ist ein experimentelles Desktop-Werkzeug für Neural Amp Modeler (NAM) Dateien.

Die Anwendung ermöglicht das Analysieren von NAM-Dateien, das Erzeugen experimenteller Varianten durch Gewichts-Mutation sowie die Erstellung von Test-WAVs und synthetischen Impulsantworten (IRs).

⚠️ Dieses Programm enthält **keine echte NeuralAmpModeler DSP-Engine** und führt keine NAM-Inferenz durch. Es dient zur Analyse, Dateiverarbeitung und zu experimentellen Gewichtsmodifikationen.

<img src="https://raw.githubusercontent.com/ManfredAabye/NAM-Workbench-WAV_IR_NAM/refs/heads/main/NAM002.png" alt="Project Badge" width="450">

---

## Funktionen

### NAM-Dateien analysieren

- Laden von `.nam` und `.json` Dateien
- Anzeige von:
  - Version
  - Architektur
  - Sample-Rate
  - Anzahl der Modelle
  - Gesamtzahl der Gewichte
- Unterstützung für:
  - Standard NAM Modelle
  - Sequential Modelle
  - SlimmableContainer / Submodels

### NAM-Dateien mutieren

Experimentelle Gewichtsmodifikation bestehender NAM-Dateien.

Merkmale:

- Architektur bleibt unverändert
- Config bleibt unverändert
- Anzahl der Gewichte bleibt unverändert
- Mehrere Varianten gleichzeitig erzeugbar
- Sanfte Mutation
- Zufallsvariante

Die erzeugten Dateien müssen anschließend mit einem offiziellen NAM-Player getestet werden.

### WAV-Werkzeuge

Erzeugung von Testsignalen:

- Gitarren-Riff
- Logarithmischer Sweep
- Impuls

Ausgabe:

- 48 kHz
- Float32 WAV

### Synthetische IR-Erzeugung

Erzeugung experimenteller Cabinet-Impulse:

Charaktere:

- Tight
- Balanced
- Roomy

Merkmale:

- Zufallsbasierte Impulsantworten
- Tiefpass-Formung
- Normalisierte Ausgabe
- 48 kHz Float WAV

### Audio-Vorschau

Optional über `sounddevice`:

- Test-WAV abspielen
- IR-Vorschau
- Wiedergabe stoppen

---

## Installation

### Python

Empfohlen:

- Python 3.13

### Abhängigkeiten

```bash
pip install numpy
pip install scipy
pip install ttkbootstrap
pip install sounddevice
```

---

## Starten

```bash
python nam_workbench.py
```

---

## Unterstützte NAM-Strukturen

### Standard WaveNet

```json
{
  "version": "0.7.0",
  "architecture": "WaveNet",
  "config": {},
  "weights": []
}
```

### Sequential

```json
{
  "architecture": "Sequential",
  "config": {
    "models": []
  }
}
```

### SlimmableContainer

```json
{
  "config": {
    "submodels": [
      {
        "model": {
          "weights": []
        }
      }
    ]
  }
}
```

---

## Wichtige Hinweise

### Keine Trainingssoftware

NAM Workbench trainiert keine Modelle.

Es werden ausschließlich vorhandene Gewichte analysiert oder experimentell verändert.

### Keine DSP-Engine

Das Programm lädt keine NAM-Dateien in Echtzeit und interpretiert keine neuronalen Netzwerke.

Für das eigentliche Abhören wird weiterhin benötigt:

<img src="https://raw.githubusercontent.com/ManfredAabye/NAM-Workbench-WAV_IR_NAM/refs/heads/main/NeuralAmpModeler.png" alt="Project Badge" width="450">

- Neural Amp Modeler Plugin (Win11 Standalone Version in der ZIP Datei)
- DIME
- andere Core-kompatible NAM-Player

### Mutationen können unbrauchbar sein

Eine erfolgreich gespeicherte Datei bedeutet nicht zwangsläufig:

- gute Klangqualität
- stabile Wiedergabe
- Kompatibilität mit allen NAM-Versionen

---

## Empfohlener Workflow

1. Funktionierende NAM-Datei laden
2. Mutationsstärke zwischen 0.005 und 0.03 verwenden
3. Varianten speichern
4. Varianten in Neural Amp Modeler testen
5. Originaldatei unverändert behalten

---

## Lizenz

MIT License

---

## Haftungsausschluss

Dieses Projekt dient ausschließlich experimentellen und edukativen Zwecken.

Für beschädigte, unbrauchbare oder inkompatible NAM-Dateien wird keine Gewähr übernommen.
