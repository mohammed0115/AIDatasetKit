"""Executable enforcement of the layered architecture.

The rule this file protects is *dependency direction*, not module isolation.
Modules inside one bounded package are expected to collaborate --
``statistics.engine`` builds on ``statistics.moments``, ``evaluation.comparison``
builds on ``evaluation.metrics`` -- and nothing here discourages that. What is
forbidden is a package reaching upward into a layer that is meant to depend on
it, and any import cycle at all.

The checks:

1. Every module belongs to a package with a declared layer, and ``LAYERS``
   names exactly the packages that exist -- no phantom layer (ARCH-008).
2. A cross-package import must target a layer at or below the importer's.
   Same-package imports are always allowed.
3. Pairs that the layer numbers would permit but the architecture forbids are
   listed in ``FORBIDDEN_PAIRS``; every package takes part in at least one.
4. ``ALLOWED_DEPENDENCIES`` lists, for every package, the packages it imports
   today. An import outside it fails, and so does a listed dependency that no
   longer exists, so the list is the exact package graph (ARCH-008, R4-C).
5. The module-level import graph is acyclic.

The test grows with the library: a new package is added to ``LAYERS`` when it is
created, which makes the layer assignment a deliberate decision rather than an
accident.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

import pytest

import aidatasetkit

PACKAGE_ROOT = Path(aidatasetkit.__file__).parent
PACKAGE_NAME = aidatasetkit.__name__

#: Layer index of every top-level package or module.
#:
#: A package may import from its own layer or below, never above. Equal-layer
#: imports across packages are permitted because they are sometimes the honest
#: design -- contorting the structure purely to avoid them produces worse code
#: than allowing them and relying on the cycle check.
LAYERS: dict[str, int] = {
    "core": 0,
    # Packaged JSON Schema assets for G9 analytical context (no upward imports).
    "schemas": 0,
    # Library-level offline/deserialization contract helpers (no upward imports).
    "security": 0,
    "statistics": 1,
    # Turns a source into a table and nothing more. It reads files and knows
    # the core types; every layer that analyses data sits above it.
    "ingestion": 1,
    # Declared schema contracts for one table. Validates frames; never mutates
    # them and never reaches into evidence.
    "contracts": 1,
    # Gen II interop contracts (E16, W9, G2-INT-01): the DatasetReference /
    # TensorBatch protocols, records with a role schema and alignment by sample
    # id. Data layer (L02); it imports core only, and only deep (to consume a
    # TensorBatch) and the capability registry import it (D-110).
    "interop": 1,
    "profiling": 2,
    "preprocessing": 3,
    "models": 3,
    # Gen II deep learning (E08, W7): sklearn-compatible MLP estimators and the
    # PyTorch training runtime (lazy torch). Beside models, in the learning
    # layer of GEN2_ARCHITECTURE §3, because models registers the MLP and may
    # not reach up a layer; it imports core (guidance from core.guidance) and,
    # since W9, interop (to consume a TensorBatch, D-110); only models and the
    # capability registry import it (D-105).
    "deep": 3,
    "visualization": 3,
    # Evidence reads every layer below it and is read by none of them. That is
    # what lets an audit record be reshaped without touching a measurement.
    "evidence": 4,
    # General-purpose tabular transforms fingerprint via evidence helpers and
    # must stay separate from model preprocessing.
    "transform": 4,
    # Temporal analytics reuses transform aggregation and evidence fingerprints.
    "trends": 4,
    # Segmentation reuses statistics, profiling, transform scaling, and G5 compare.
    "segmentation": 4,
    "training": 4,
    "evaluation": 4,
    "prediction": 4,
    # The CLI sits above orchestration (W8): its agent commands build plans.
    "cli": 8,
    "facade": 5,
    # Gen II capability registry (E19, W8, G2-CAP-01): describes every public
    # function of the Gen II engines (and two plan-step adapters of Gen I
    # training/profiling) from the code. It imports the engines it describes
    # and nothing imports it except orchestration and the CLI (D-107).
    "capabilities": 6,
    # Gen II orchestration (E19, W8, G2-ORC-01..03): plans, rules, approvals
    # and execution. The top library layer: it reaches the engines only
    # through the capability registry and owns no algorithm (D-107).
    "orchestration": 7,
    # Gen II validation engine (E10, G2-ISO-01): composes training, evaluation,
    # statistics and evidence through their public functions. It sits above
    # every package it uses and below nothing but the facade and the CLI.
    "validation": 5,
    # Gen II optimisation engine (E11, W2): scores every trial through the
    # validation engine, so it sits beside it and may import it; validation and
    # everything below must not import optimisation (forbidden pairs below).
    "optimization": 5,
    # Gen II explainability engine (E12, W3): explains fitted models on
    # held-out rows; draws folds through validation for the stability check.
    # Nothing below the facade imports it, nor do validation/optimization.
    "explain": 5,
    # Gen II diagnostics (E10 extension, W3): calibration, thresholds and
    # subgroup metrics on held-out rows. Independent of explain and of the
    # search engine; nothing below the facade imports it.
    "diagnostics": 5,
    # Gen II model lifecycle (E14, W4): saves, verifies, loads and describes
    # fitted models and predicts in batches. It reads what training, prediction,
    # ingestion and diagnostics produce; no engine below the facade imports it.
    "lifecycle": 5,
    # Gen II monitoring (E15, W5): compares current rows and a model's outputs
    # and scores with reference rows or a model's saved input profile. It reads
    # lifecycle (loaded models, signatures, manifest evidence), prediction,
    # training and statistics; it never fits. Nothing below the facade imports it.
    "monitoring": 5,
    # Gen II governance (E17, W5): fairness metrics of a fitted model on held-out
    # rows, and data cards from a profile and provenance (reusing the model
    # card's field type from lifecycle). Placed with the engines rather than as
    # a low cross-cutting layer because it reads fitted models (D-102).
    "governance": 5,
    # Gen II forecasting (E09, W6): fits ETS/ARIMA through statsmodels (lazy),
    # backtests against the Gen I naive baselines from trends, reads the shared
    # guidance helper and the bootstrap interval. A new package rather than
    # trends.models so trends (layer 4) stays free of evidence and of the
    # optional backend (D-103). Nothing below the facade imports it.
    "forecasting": 5,
    # Measurement harness may call any analytical layer; nothing imports it.
    "benchmark": 6,
    # Gen II W13 anomaly detection (D-150, D-151): Isolation Forest and the
    # deep autoencoder over the shared numeric matrix (core). Beside deep in the
    # learning layer; it imports core and deep, and only the facade imports it.
    "anomaly": 3,
    # Gen II W13 decomposition and embedding (D-149): PCA, ICA, t-SNE, UMAP as
    # analysis tools; reuses the preprocessing reducers and draws through the
    # visualization layer. Only the facade imports it.
    "decomposition": 4,
}

#: Pairs that the layer numbers alone would permit but the agreed architecture
#: forbids. Kept explicit so the intent is readable rather than encoded in
#: carefully chosen integers.
FORBIDDEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        # --- Gen II W13: the new analysis packages fit nothing through the
        # training layer and never reach the facade or the engines above. ---
        ("anomaly", "facade"),
        ("anomaly", "training"),
        ("anomaly", "validation"),
        ("decomposition", "facade"),
        ("decomposition", "training"),
        ("decomposition", "models"),
        ("models", "anomaly"),
        ("preprocessing", "anomaly"),
        ("preprocessing", "decomposition"),
        ("profiling", "anomaly"),
        ("models", "preprocessing"),
        ("preprocessing", "models"),
        # A model describes what it needs; it does not inspect data to find out.
        # The layer numbers permit this import, so it is named explicitly.
        ("models", "profiling"),
        ("models", "statistics"),
        ("preprocessing", "profiling"),
        # Exploratory analysis must stay useful before any model exists, so the
        # visualization layer knows nothing about models or preprocessing.
        ("visualization", "models"),
        ("visualization", "preprocessing"),
        # Evidence aggregates; nothing may depend on it. A measurement layer that
        # imported the audit record could not be changed without changing the
        # record's format, which is the cycle this whole layer exists to avoid.
        ("core", "evidence"),
        ("statistics", "evidence"),
        ("profiling", "evidence"),
        ("preprocessing", "evidence"),
        ("models", "evidence"),
        ("visualization", "evidence"),
        # Training and evaluation sit on evidence's layer, so the numbers alone
        # permit them to import it. They must not: evidence aggregates what other
        # layers established, and a training run that wrote its own audit record
        # would make the record's shape a dependency of the orchestration.
        ("training", "evidence"),
        ("evaluation", "evidence"),
        # Evaluation computes metrics from arrays. It has no business knowing
        # which models exist, how data is prepared, or how a run is orchestrated.
        ("evaluation", "models"),
        ("evaluation", "preprocessing"),
        ("evaluation", "profiling"),
        ("evaluation", "training"),
        ("evaluation", "visualization"),
        # Nothing below the orchestration layer may reach back up into it.
        ("core", "training"),
        ("statistics", "training"),
        ("profiling", "training"),
        ("preprocessing", "training"),
        ("models", "training"),
        ("visualization", "training"),
        ("evidence", "training"),
        ("core", "evaluation"),
        ("statistics", "evaluation"),
        ("profiling", "evaluation"),
        ("preprocessing", "evaluation"),
        ("models", "evaluation"),
        ("visualization", "evaluation"),
        ("evidence", "evaluation"),
        # Prediction applies a fitted model and learns nothing. It has no reason
        # to know how data is prepared, how a run is orchestrated, or what an
        # audit record looks like.
        ("prediction", "preprocessing"),
        ("prediction", "profiling"),
        ("prediction", "evidence"),
        ("prediction", "evaluation"),
        ("prediction", "visualization"),
        ("core", "prediction"),
        ("statistics", "prediction"),
        ("profiling", "prediction"),
        ("preprocessing", "prediction"),
        ("models", "prediction"),
        ("visualization", "prediction"),
        ("evidence", "prediction"),
        ("training", "prediction"),
        ("evaluation", "prediction"),
        # The facade is the top of the library. It may reach anything below it;
        # nothing below may reach back. A domain layer that imported the
        # convenience wrapper would make the wrapper load-bearing, and the
        # architecture it exists to present would start depending on it.
        ("core", "facade"),
        ("statistics", "facade"),
        ("profiling", "facade"),
        ("preprocessing", "facade"),
        ("models", "facade"),
        ("visualization", "facade"),
        ("evidence", "facade"),
        ("training", "facade"),
        ("evaluation", "facade"),
        ("prediction", "facade"),
        ("cli", "facade"),
        # The CLI orchestrates. Nothing imports it.
        ("core", "cli"),
        ("profiling", "cli"),
        ("preprocessing", "cli"),
        ("models", "cli"),
        ("evidence", "cli"),
        ("models", "visualization"),
        ("preprocessing", "visualization"),
        # Transforms reshape tables; preprocessing builds model matrices.
        ("transform", "preprocessing"),
        ("preprocessing", "transform"),
        ("transform", "models"),
        ("models", "transform"),
        ("transform", "training"),
        ("transform", "evaluation"),
        ("transform", "prediction"),
        ("transform", "facade"),
        ("transform", "cli"),
        ("training", "transform"),
        ("evaluation", "transform"),
        ("prediction", "transform"),
        # Evidence aggregates audits; transform may read fingerprint helpers
        # (equal layer) but must not be imported by lower measurement layers.
        ("core", "transform"),
        ("statistics", "transform"),
        ("profiling", "transform"),
        ("ingestion", "transform"),
        ("visualization", "transform"),
        # Trends (G5) sits with transform; lower layers and orchestration must
        # not import it. It may reuse transform + evidence helpers.
        ("transform", "trends"),
        ("trends", "preprocessing"),
        ("preprocessing", "trends"),
        ("trends", "models"),
        ("models", "trends"),
        ("trends", "training"),
        ("trends", "evaluation"),
        ("trends", "prediction"),
        ("trends", "facade"),
        ("trends", "cli"),
        ("training", "trends"),
        ("evaluation", "trends"),
        ("prediction", "trends"),
        ("core", "trends"),
        ("statistics", "trends"),
        ("profiling", "trends"),
        ("ingestion", "trends"),
        ("visualization", "trends"),
        # --- R4-C (ARCH-008): packages that were in no pair. ---
        # Ingestion turns a source into a table; it never writes audit records.
        ("ingestion", "evidence"),
        # Contracts validate frames; they never reach into evidence or into the
        # layers that transform or analyse data.
        ("contracts", "evidence"),
        ("contracts", "transform"),
        ("contracts", "trends"),
        ("contracts", "profiling"),
        # Segmentation is an analysis built on statistics, profiling, transform
        # and trends. It knows nothing about models or their preparation, and
        # no layer below the facade depends on it.
        ("segmentation", "models"),
        ("segmentation", "preprocessing"),
        ("segmentation", "training"),
        ("segmentation", "evaluation"),
        ("segmentation", "prediction"),
        ("segmentation", "visualization"),
        ("core", "segmentation"),
        ("statistics", "segmentation"),
        ("ingestion", "segmentation"),
        ("contracts", "segmentation"),
        ("profiling", "segmentation"),
        ("preprocessing", "segmentation"),
        ("models", "segmentation"),
        ("visualization", "segmentation"),
        ("evidence", "segmentation"),
        ("transform", "segmentation"),
        ("trends", "segmentation"),
        ("training", "segmentation"),
        ("evaluation", "segmentation"),
        ("prediction", "segmentation"),
        # --- Gen II, G2-ISO-01: nothing below the facade imports validation. ---
        # Validation orchestrates training and evaluation; a lower layer that
        # imported it would make the estimate a dependency of what it measures.
        ("core", "validation"),
        ("ingestion", "validation"),
        ("transform", "validation"),
        ("contracts", "validation"),
        ("preprocessing", "validation"),
        ("profiling", "validation"),
        ("statistics", "validation"),
        ("models", "validation"),
        ("training", "validation"),
        ("evaluation", "validation"),
        ("evidence", "validation"),
        ("prediction", "validation"),
        ("trends", "validation"),
        ("segmentation", "validation"),
        ("visualization", "validation"),
        ("schemas", "validation"),
        ("security", "validation"),
        ("benchmark", "validation"),
        # --- Gen II W2: nothing below the facade imports optimization, and the
        # validation engine it builds on never reaches back up into it. ---
        ("core", "optimization"),
        ("ingestion", "optimization"),
        ("transform", "optimization"),
        ("contracts", "optimization"),
        ("preprocessing", "optimization"),
        ("profiling", "optimization"),
        ("statistics", "optimization"),
        ("models", "optimization"),
        ("training", "optimization"),
        ("evaluation", "optimization"),
        ("evidence", "optimization"),
        ("prediction", "optimization"),
        ("trends", "optimization"),
        ("segmentation", "optimization"),
        ("visualization", "optimization"),
        ("schemas", "optimization"),
        ("security", "optimization"),
        ("benchmark", "optimization"),
        ("validation", "optimization"),
        # --- Gen II W3: nothing below the facade imports explain or diagnostics;
        # the engines they build on never reach back up, and the two stay
        # independent of each other. ---
        ("core", "explain"),
        ("ingestion", "explain"),
        ("transform", "explain"),
        ("contracts", "explain"),
        ("preprocessing", "explain"),
        ("profiling", "explain"),
        ("statistics", "explain"),
        ("models", "explain"),
        ("training", "explain"),
        ("evaluation", "explain"),
        ("evidence", "explain"),
        ("prediction", "explain"),
        ("trends", "explain"),
        ("segmentation", "explain"),
        ("visualization", "explain"),
        ("schemas", "explain"),
        ("security", "explain"),
        ("benchmark", "explain"),
        ("validation", "explain"),
        ("optimization", "explain"),
        ("core", "diagnostics"),
        ("ingestion", "diagnostics"),
        ("transform", "diagnostics"),
        ("contracts", "diagnostics"),
        ("preprocessing", "diagnostics"),
        ("profiling", "diagnostics"),
        ("statistics", "diagnostics"),
        ("models", "diagnostics"),
        ("training", "diagnostics"),
        ("evaluation", "diagnostics"),
        ("evidence", "diagnostics"),
        ("prediction", "diagnostics"),
        ("trends", "diagnostics"),
        ("segmentation", "diagnostics"),
        ("visualization", "diagnostics"),
        ("schemas", "diagnostics"),
        ("security", "diagnostics"),
        ("benchmark", "diagnostics"),
        ("validation", "diagnostics"),
        ("optimization", "diagnostics"),
        ("explain", "diagnostics"),
        ("diagnostics", "explain"),
        # --- Gen II W4: nothing below the facade imports lifecycle, and no other
        # Gen II engine reaches into it (it reads them, never the reverse). ---
        ("core", "lifecycle"),
        ("ingestion", "lifecycle"),
        ("transform", "lifecycle"),
        ("contracts", "lifecycle"),
        ("preprocessing", "lifecycle"),
        ("profiling", "lifecycle"),
        ("statistics", "lifecycle"),
        ("models", "lifecycle"),
        ("training", "lifecycle"),
        ("evaluation", "lifecycle"),
        ("evidence", "lifecycle"),
        ("prediction", "lifecycle"),
        ("trends", "lifecycle"),
        ("segmentation", "lifecycle"),
        ("visualization", "lifecycle"),
        ("schemas", "lifecycle"),
        ("security", "lifecycle"),
        ("benchmark", "lifecycle"),
        ("validation", "lifecycle"),
        ("optimization", "lifecycle"),
        ("explain", "lifecycle"),
        ("diagnostics", "lifecycle"),
        # --- Gen II W5: nothing below the facade imports monitoring or governance;
        # the engines they read never reach back up, and the two stay independent. ---
        ("core", "monitoring"),
        ("ingestion", "monitoring"),
        ("transform", "monitoring"),
        ("contracts", "monitoring"),
        ("preprocessing", "monitoring"),
        ("profiling", "monitoring"),
        ("statistics", "monitoring"),
        ("models", "monitoring"),
        ("training", "monitoring"),
        ("evaluation", "monitoring"),
        ("evidence", "monitoring"),
        ("prediction", "monitoring"),
        ("trends", "monitoring"),
        ("segmentation", "monitoring"),
        ("visualization", "monitoring"),
        ("schemas", "monitoring"),
        ("security", "monitoring"),
        ("benchmark", "monitoring"),
        ("validation", "monitoring"),
        ("optimization", "monitoring"),
        ("explain", "monitoring"),
        ("diagnostics", "monitoring"),
        ("lifecycle", "monitoring"),
        ("core", "governance"),
        ("ingestion", "governance"),
        ("transform", "governance"),
        ("contracts", "governance"),
        ("preprocessing", "governance"),
        ("profiling", "governance"),
        ("statistics", "governance"),
        ("models", "governance"),
        ("training", "governance"),
        ("evaluation", "governance"),
        ("evidence", "governance"),
        ("prediction", "governance"),
        ("trends", "governance"),
        ("segmentation", "governance"),
        ("visualization", "governance"),
        ("schemas", "governance"),
        ("security", "governance"),
        ("benchmark", "governance"),
        ("validation", "governance"),
        ("optimization", "governance"),
        ("explain", "governance"),
        ("diagnostics", "governance"),
        ("lifecycle", "governance"),
        ("monitoring", "governance"),
        ("governance", "monitoring"),
        # --- Gen II W6: nothing below the facade imports forecasting, and it
        # stays independent of the other Gen II engines in both directions. ---
        ("core", "forecasting"),
        ("ingestion", "forecasting"),
        ("transform", "forecasting"),
        ("contracts", "forecasting"),
        ("preprocessing", "forecasting"),
        ("profiling", "forecasting"),
        ("statistics", "forecasting"),
        ("models", "forecasting"),
        ("training", "forecasting"),
        ("evaluation", "forecasting"),
        ("evidence", "forecasting"),
        ("prediction", "forecasting"),
        ("trends", "forecasting"),
        ("segmentation", "forecasting"),
        ("visualization", "forecasting"),
        ("schemas", "forecasting"),
        ("security", "forecasting"),
        ("benchmark", "forecasting"),
        ("validation", "forecasting"),
        ("optimization", "forecasting"),
        ("explain", "forecasting"),
        ("diagnostics", "forecasting"),
        ("lifecycle", "forecasting"),
        ("monitoring", "forecasting"),
        ("governance", "forecasting"),
        ("forecasting", "validation"),
        ("forecasting", "optimization"),
        ("forecasting", "explain"),
        ("forecasting", "diagnostics"),
        ("forecasting", "lifecycle"),
        ("forecasting", "monitoring"),
        ("forecasting", "governance"),
        # --- Gen II W7: only models (which registers the MLP) imports deep, and
        # deep imports nothing but core: the estimators stay usable by every engine
        # through the scikit-learn contract, never through an import of deep. ---
        ("core", "deep"),
        ("schemas", "deep"),
        ("security", "deep"),
        ("statistics", "deep"),
        ("ingestion", "deep"),
        ("contracts", "deep"),
        ("profiling", "deep"),
        ("preprocessing", "deep"),
        ("visualization", "deep"),
        ("evidence", "deep"),
        ("transform", "deep"),
        ("trends", "deep"),
        ("segmentation", "deep"),
        ("training", "deep"),
        ("evaluation", "deep"),
        ("prediction", "deep"),
        ("validation", "deep"),
        ("optimization", "deep"),
        ("explain", "deep"),
        ("diagnostics", "deep"),
        ("lifecycle", "deep"),
        ("monitoring", "deep"),
        ("governance", "deep"),
        ("forecasting", "deep"),
        ("cli", "deep"),
        ("deep", "statistics"),
        ("deep", "ingestion"),
        ("deep", "contracts"),
        ("deep", "profiling"),
        ("deep", "preprocessing"),
        ("deep", "models"),
        ("deep", "visualization"),
        ("deep", "evidence"),
        ("deep", "transform"),
        ("deep", "trends"),
        ("deep", "segmentation"),
        ("deep", "training"),
        ("deep", "evaluation"),
        ("deep", "prediction"),
        ("deep", "validation"),
        ("deep", "optimization"),
        ("deep", "explain"),
        ("deep", "diagnostics"),
        ("deep", "lifecycle"),
        ("deep", "monitoring"),
        ("deep", "governance"),
        ("deep", "forecasting"),
        ("deep", "schemas"),
        ("deep", "security"),
        # --- Gen II W8: only orchestration and the CLI import the capability
        # registry, and only the CLI imports orchestration; orchestration
        # reaches every engine through the registry, never directly (D-107). ---
        *((component, "capabilities") for component in (
            "core", "schemas", "security", "statistics", "ingestion", "contracts",
            "profiling", "preprocessing", "models", "deep", "visualization", "evidence",
            "transform", "trends", "segmentation", "training", "evaluation", "prediction",
            "validation", "optimization", "explain", "diagnostics", "lifecycle",
            "monitoring", "governance", "forecasting", "facade", "benchmark")),
        *((component, "orchestration") for component in (
            "core", "schemas", "security", "statistics", "ingestion", "contracts",
            "profiling", "preprocessing", "models", "deep", "visualization", "evidence",
            "transform", "trends", "segmentation", "training", "evaluation", "prediction",
            "validation", "optimization", "explain", "diagnostics", "lifecycle",
            "monitoring", "governance", "forecasting", "facade", "benchmark",
            "capabilities")),
        # --- Gen II W9: interop imports nothing but core; only deep and the
        # capability registry import it (D-110). ---
        *(("interop", component) for component in (
            "schemas", "security", "statistics", "ingestion", "contracts", "profiling",
            "preprocessing", "models", "deep", "visualization", "evidence", "transform",
            "trends", "segmentation", "training", "evaluation", "prediction", "validation",
            "optimization", "explain", "diagnostics", "lifecycle", "monitoring",
            "governance", "forecasting", "capabilities", "orchestration")),
        *((component, "interop") for component in (
            "core", "schemas", "security", "statistics", "ingestion", "contracts",
            "profiling", "preprocessing", "models", "visualization", "evidence",
            "transform", "trends", "segmentation", "training", "evaluation", "prediction",
            "validation", "optimization", "explain", "diagnostics", "lifecycle",
            "monitoring", "governance", "forecasting", "orchestration")),
        *(("orchestration", component) for component in (
            "schemas", "security", "statistics", "ingestion", "contracts", "profiling",
            "preprocessing", "models", "deep", "visualization", "evidence", "transform",
            "trends", "segmentation", "training", "evaluation", "prediction", "validation",
            "optimization", "explain", "diagnostics", "lifecycle", "monitoring",
            "governance", "forecasting")),
    }
)

#: Packages nothing else may import: the CLI and the benchmark harness are
#: entry points, and the facade is only ever the top of the library. Expanded
#: below into a pair per package so every package (including ``schemas`` and
#: ``security``) is named in the forbidden set.
SINKS: frozenset[str] = frozenset({"cli", "facade", "benchmark"})

FORBIDDEN_PAIRS = FORBIDDEN_PAIRS | frozenset(
    (component, sink) for component in LAYERS for sink in SINKS if component != sink
)

#: The exact package-level import graph (R4-C, ARCH-008). Every package is a
#: key, including those that import nothing. Adding a cross-package import
#: means adding it here, as a reviewed decision; removing one means deleting it
#: here, so the table never describes a dependency that no longer exists.
#:
#: Edges kept as found rather than endorsed (each is allowed by the layer
#: numbers and named in no forbidden pair):
#:
#: * ``transform -> evidence`` and ``trends -> evidence``: they import
#:   ``evidence.fingerprint`` only. ARCH-007 (R4-B) moves the fingerprint into
#:   ``core``; when it lands, delete ``evidence`` from both entries.
#: * ``evidence -> ingestion`` / ``evidence -> contracts`` / ``evidence ->
#:   profiling``: evidence reads the layers below it, by design.
#: * ``profiling -> ingestion``: profiling of a file source reads it through
#:   ingestion.
#: * ``segmentation -> transform`` / ``segmentation -> trends``: segmentation
#:   reuses transform scaling and the G5 comparison.
ALLOWED_DEPENDENCIES: dict[str, frozenset[str]] = {
    "core": frozenset(),
    "schemas": frozenset(),
    "security": frozenset(),
    "statistics": frozenset({"core"}),
    "ingestion": frozenset({"core"}),
    "contracts": frozenset({"core"}),
    "profiling": frozenset({"core", "ingestion", "statistics"}),
    "preprocessing": frozenset({"core"}),
    "models": frozenset({"core", "deep"}),
    "deep": frozenset({"core", "interop"}),
    "interop": frozenset({"core"}),
    "visualization": frozenset({"core", "profiling", "statistics"}),
    "evidence": frozenset({"contracts", "core", "ingestion", "profiling"}),
    "transform": frozenset({"contracts", "core", "statistics"}),
    "trends": frozenset({"contracts", "core", "statistics", "transform"}),
    "segmentation": frozenset({"core", "profiling", "statistics", "transform", "trends"}),
    "training": frozenset({"core", "evaluation", "models", "preprocessing", "profiling"}),
    "evaluation": frozenset({"core"}),
    "prediction": frozenset({"core"}),
    "facade": frozenset(
        {
            "contracts",
            "core",
            "evidence",
            "ingestion",
            "models",
            "prediction",
            "preprocessing",
            "profiling",
            "segmentation",
            "statistics",
            "training",
            "transform",
            "optimization",
            "trends",
            "validation",
            "visualization",
            "explain",
            "diagnostics",
            "lifecycle",
            "monitoring",
            "governance",
            "forecasting",
            "anomaly",
        }
    ),
    "optimization": frozenset(
        {
            "core",
            "evaluation",
            "evidence",
            "models",
            "preprocessing",
            "profiling",
            "training",
            "validation",
        }
    ),
    "explain": frozenset(
        {"core", "evidence", "preprocessing", "profiling", "training", "validation"}
    ),
    "diagnostics": frozenset(
        {
            "core",
            "evaluation",
            "evidence",
            "preprocessing",
            "profiling",
            "training",
            "validation",
        }
    ),
    "lifecycle": frozenset(
        {
            "core",
            "diagnostics",
            "evidence",
            "ingestion",
            "prediction",
            "preprocessing",
            "training",
        }
    ),
    "monitoring": frozenset(
        {
            "core",
            "evaluation",
            "evidence",
            "lifecycle",
            "prediction",
            "statistics",
            "training",
        }
    ),
    "governance": frozenset(
        {"core", "evidence", "lifecycle", "profiling", "training"}
    ),
    "forecasting": frozenset({"core", "evidence", "statistics", "trends"}),
    "anomaly": frozenset({"core", "deep"}),
    "decomposition": frozenset({"core", "preprocessing", "visualization"}),
    "validation": frozenset(
        {
            "core",
            "evaluation",
            "evidence",
            "models",
            "preprocessing",
            "profiling",
            "statistics",
            "training",
        }
    ),
    "capabilities": frozenset(
        {
            "core",
            "deep",
            "diagnostics",
            "explain",
            "forecasting",
            "governance",
            "interop",
            "lifecycle",
            "models",
            "monitoring",
            "optimization",
            "profiling",
            "training",
            "validation",
        }
    ),
    "orchestration": frozenset({"capabilities", "core"}),
    "cli": frozenset(
        {
            "capabilities",
            "orchestration",
            "contracts",
            "core",
            "evidence",
            "ingestion",
            "models",
            "preprocessing",
            "profiling",
            "transform",
            "visualization",
        }
    ),
    "benchmark": frozenset({"core"}),
}


def _module_files() -> list[Path]:
    return sorted(PACKAGE_ROOT.rglob("*.py"))


def _module_name(path: Path) -> str:
    """Return the dotted module name for a file inside the package."""
    relative = path.relative_to(PACKAGE_ROOT).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join([PACKAGE_NAME, *parts])


def _component_of(path: Path) -> str:
    """Return the top-level package or module a file belongs to."""
    relative = path.relative_to(PACKAGE_ROOT)
    return relative.parts[0] if len(relative.parts) > 1 else relative.stem


def _imported_modules(path: Path) -> set[str]:
    """Return the dotted ``aidatasetkit`` modules that ``path`` imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == PACKAGE_NAME or alias.name.startswith(f"{PACKAGE_NAME}."):
                    imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise AssertionError(
                    f"{path} uses a relative import. The project uses absolute imports "
                    "only, which is what makes this analysis exact."
                )
            if node.module == PACKAGE_NAME:
                # `from aidatasetkit import models` reaches a sibling component
                # just as surely as importing its module path, but records only
                # the root as the module, so the names carry the components.
                #
                # `from aidatasetkit import __version__` is a different thing: a
                # string constant, not a layer. Only names that are really
                # modules count, which is what separates a cross-layer import
                # from reading a symbol off the package root.
                for alias in node.names:
                    if _is_submodule(alias.name):
                        imported.add(f"{PACKAGE_NAME}.{alias.name}")
            elif node.module and node.module.startswith(f"{PACKAGE_NAME}."):
                imported.add(node.module)

    return imported


def _is_submodule(name: str) -> bool:
    """Whether ``name`` is a module or package inside ``aidatasetkit``.

    Asked of the filesystem rather than guessed from the spelling: a private
    name convention would be a rule about style, and this test is about
    structure.
    """
    return (PACKAGE_ROOT / name).is_dir() or (PACKAGE_ROOT / f"{name}.py").is_file()


def _component_from_module(module: str) -> str | None:
    """Return the component a dotted module belongs to, or None for the root."""
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else None


def _layer_of(component: str) -> int:
    if component not in LAYERS:
        raise AssertionError(
            f"Component {component!r} has no declared layer. Add it to LAYERS in this "
            "test as a deliberate architectural decision."
        )
    return LAYERS[component]


@pytest.mark.parametrize("path", _module_files(), ids=lambda p: p.name)
def test_module_belongs_to_a_declared_layer(path: Path) -> None:
    component = _component_of(path)
    if component == "__init__":
        return
    _layer_of(component)


def _components() -> set[str]:
    return {_component_of(path) for path in _module_files()} - {"__init__"}


def _package_graph() -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {component: set() for component in _components()}
    for path in _module_files():
        component = _component_of(path)
        if component == "__init__":
            continue
        for module in _imported_modules(path):
            target = _component_from_module(module)
            if target is not None and target != component:
                graph[component].add(target)
    return graph


def test_layers_name_exactly_the_packages_that_exist() -> None:
    """No declared layer without a package, no package without a layer (ARCH-008)."""
    existing = _components()
    assert set(LAYERS) == existing, (
        f"declared but absent: {sorted(set(LAYERS) - existing)}; "
        f"present but undeclared: {sorted(existing - set(LAYERS))}"
    )


def test_every_package_takes_part_in_a_forbidden_pair() -> None:
    named = {component for pair in FORBIDDEN_PAIRS for component in pair}
    assert set(LAYERS) <= named, f"in no pair: {sorted(set(LAYERS) - named)}"
    assert named <= set(LAYERS), f"pairs name unknown packages: {sorted(named - set(LAYERS))}"


def test_allowed_dependencies_cover_every_package_and_respect_the_rules() -> None:
    assert set(ALLOWED_DEPENDENCIES) == set(LAYERS)
    problems: list[str] = []
    for source, targets in ALLOWED_DEPENDENCIES.items():
        for target in targets:
            if target not in LAYERS or target == source:
                problems.append(f"{source} -> {target}: not another declared package")
            elif LAYERS[target] > LAYERS[source]:
                problems.append(f"{source} -> {target}: points up a layer")
            elif (source, target) in FORBIDDEN_PAIRS:
                problems.append(f"{source} -> {target}: listed as forbidden")
    assert not problems, "\n  ".join(problems)


def test_the_package_graph_is_exactly_the_allowed_one() -> None:
    """Every cross-package import is a listed decision, and every listing is real."""
    graph = _package_graph()
    unexpected = [
        f"{source} -> {target}"
        for source, targets in sorted(graph.items())
        for target in sorted(targets - ALLOWED_DEPENDENCIES.get(source, frozenset()))
    ]
    stale = [
        f"{source} -> {target}"
        for source, targets in sorted(ALLOWED_DEPENDENCIES.items())
        for target in sorted(targets - graph.get(source, set()))
    ]
    assert not unexpected, (
        "Imports not in ALLOWED_DEPENDENCIES (add them deliberately):\n  "
        + "\n  ".join(unexpected)
    )
    assert not stale, (
        "ALLOWED_DEPENDENCIES lists imports that no longer exist (delete them):\n  "
        + "\n  ".join(stale)
    )


def test_dependency_direction_is_never_reversed() -> None:
    """A package may import from its own layer or below, never above."""
    violations: list[str] = []

    for path in _module_files():
        component = _component_of(path)
        if component == "__init__":
            continue
        source_layer = _layer_of(component)

        for module in _imported_modules(path):
            target = _component_from_module(module)
            if target is None or target == component:
                continue
            if _layer_of(target) > source_layer:
                violations.append(
                    f"{path.relative_to(PACKAGE_ROOT)} (layer {source_layer}) "
                    f"imports {module} (layer {_layer_of(target)})"
                )

    assert not violations, "Dependency direction reversed:\n  " + "\n  ".join(violations)


def test_explicitly_forbidden_package_pairs_stay_separate() -> None:
    """Some same-layer pairs are separated on purpose, not by layer arithmetic.

    ``models`` and ``preprocessing`` must not know about each other: they exchange
    information only through ``core`` types, which is what allows one preprocessor
    to be shared by every model with the same capability profile.
    """
    violations: list[str] = []

    for path in _module_files():
        component = _component_of(path)
        if component == "__init__":
            continue
        for module in _imported_modules(path):
            target = _component_from_module(module)
            if target and (component, target) in FORBIDDEN_PAIRS:
                violations.append(f"{path.relative_to(PACKAGE_ROOT)} imports {module}")

    assert not violations, "Forbidden package coupling:\n  " + "\n  ".join(violations)


def test_sibling_collaboration_inside_a_package_is_allowed() -> None:
    """Guards the rule itself: same-package imports must never be reported.

    Without this, a future tightening of the direction check could quietly ban
    the modular decomposition the architecture depends on.
    """
    for importer, imported in [
        ("statistics", f"{PACKAGE_NAME}.statistics.moments"),
        ("evaluation", f"{PACKAGE_NAME}.evaluation.metrics"),
        ("models", f"{PACKAGE_NAME}.models.registry"),
    ]:
        target = _component_from_module(imported)
        assert target == importer
        assert (importer, target) not in FORBIDDEN_PAIRS


def test_the_package_root_is_the_only_module_that_may_import_everything() -> None:
    """``aidatasetkit/__init__.py`` is the assembly point and is exempt by design."""
    root_init = PACKAGE_ROOT / "__init__.py"
    assert root_init.exists()
    components = {
        _component_from_module(module) for module in _imported_modules(root_init)
    }
    assert components - {None} <= set(LAYERS)


def test_core_depends_on_nothing_internal_except_core() -> None:
    for path in (PACKAGE_ROOT / "core").glob("*.py"):
        targets = {_component_from_module(module) for module in _imported_modules(path)}
        assert targets - {None} <= {"core"}, f"{path.name} reaches outside core"


@pytest.mark.parametrize("package", ["schemas", "security"])
def test_layer_zero_helpers_depend_on_core_at_most(package: str) -> None:
    for path in (PACKAGE_ROOT / package).rglob("*.py"):
        targets = {_component_from_module(module) for module in _imported_modules(path)}
        assert targets - {None} <= {"core", package}, f"{path.name} reaches outside {package}"


def test_the_import_graph_is_acyclic() -> None:
    """No cycles anywhere, including between siblings in the same package."""
    known_modules = {_module_name(path) for path in _module_files()}
    graph: dict[str, set[str]] = defaultdict(set)

    for path in _module_files():
        source = _module_name(path)
        graph[source] = {
            module for module in _imported_modules(path) if module in known_modules
        } - {source}

    visiting: set[str] = set()
    settled: set[str] = set()

    def walk(module: str, trail: tuple[str, ...]) -> None:
        if module in settled:
            return
        if module in visiting:
            cycle = " -> ".join(trail[trail.index(module) :] + (module,))
            raise AssertionError(f"Import cycle: {cycle}")
        visiting.add(module)
        for dependency in sorted(graph[module]):
            walk(dependency, trail + (module,))
        visiting.discard(module)
        settled.add(module)

    for module in sorted(graph):
        walk(module, ())


#: Packages that must never import the Gen II validation engine (G2-ISO-01).
LOWER_THAN_VALIDATION = (
    "core", "ingestion", "transform", "contracts", "preprocessing", "profiling",
    "statistics", "models", "training", "evaluation",
)


@pytest.mark.parametrize("package", LOWER_THAN_VALIDATION)
def test_no_lower_layer_imports_validation(package: str) -> None:
    """G2-ISO-01: validation sits above what it measures, and only above it.

    Checked two ways: the pair is declared forbidden (so a future edit of the
    tables cannot quietly allow it), and no module of ``package`` imports it.
    """
    assert (package, "validation") in FORBIDDEN_PAIRS
    assert LAYERS[package] <= LAYERS["validation"]
    offenders = [
        f"{path.relative_to(PACKAGE_ROOT)} imports {module}"
        for path in (PACKAGE_ROOT / package).rglob("*.py")
        for module in _imported_modules(path)
        if _component_from_module(module) == "validation"
    ]
    assert not offenders, offenders


def test_the_validation_layer_rule_catches_a_violation(tmp_path: Path) -> None:
    """Guards the check itself: an import of validation from training is caught."""
    probe = tmp_path / "probe.py"
    probe.write_text("from aidatasetkit.validation import cross_validate\n", encoding="utf-8")
    targets = {_component_from_module(module) for module in _imported_modules(probe)}
    assert "validation" in targets
    assert ("training", "validation") in FORBIDDEN_PAIRS


#: Packages that must never import the Gen II optimisation engine (W2).
LOWER_THAN_OPTIMIZATION = (*LOWER_THAN_VALIDATION, "evidence", "validation")


@pytest.mark.parametrize("package", LOWER_THAN_OPTIMIZATION)
def test_no_lower_layer_imports_optimization(package: str) -> None:
    """Optimisation builds on validation; nothing it builds on may import it."""
    assert (package, "optimization") in FORBIDDEN_PAIRS
    assert LAYERS[package] <= LAYERS["optimization"]
    offenders = [
        f"{path.relative_to(PACKAGE_ROOT)} imports {module}"
        for path in (PACKAGE_ROOT / package).rglob("*.py")
        for module in _imported_modules(path)
        if _component_from_module(module) == "optimization"
    ]
    assert not offenders, offenders


def test_the_optimization_layer_rule_catches_a_violation(tmp_path: Path) -> None:
    """Guards the check itself: an import of optimization from validation is caught."""
    probe = tmp_path / "probe.py"
    probe.write_text("from aidatasetkit.optimization import tune\n", encoding="utf-8")
    targets = {_component_from_module(module) for module in _imported_modules(probe)}
    assert "optimization" in targets
    assert ("validation", "optimization") in FORBIDDEN_PAIRS
