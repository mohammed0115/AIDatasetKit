"""Interoperability contracts with other libraries (Gen II, E16, W9, G2-INT-01).

Layer 1 of the import-boundary test (beside ingestion and contracts; the L02
data layer of GEN2_ARCHITECTURE §3): it imports ``core`` only, and only ``deep``
(to consume a ``TensorBatch``) and the capability registry import it. No other library is imported: the contracts are
*shapes* (protocols) and *files* (records with a role schema), so an image,
text or audio library can hand data over without either side importing the
other.

What it does:

* the protocols :class:`DatasetReference` and :class:`TensorBatch`
  (``typing.Protocol``, checked in value by :func:`check_dataset_reference` /
  :func:`check_tensor_batch`), with ready-made :class:`DatasetRef` and
  :class:`ArrayBatch`;
* :func:`load_records`: a records CSV and its ``schema.json`` role sidecar,
  validated (schema version, closed role set, dtypes, header, fingerprint),
  mapped to features / target / groups / predefined split for the engines
  (:class:`RecordsFrame`), qa and meta columns kept out of the model inputs;
* :func:`align_samples`, :func:`split_by_sample` and
  :func:`check_split_consistency`: several modalities aligned by sample id,
  with folds drawn once over sample ids (group-aware) so no sample or group is
  on two sides in any modality (Scenario F).

What it does not do: decode images, audio or text, call any other library,
train or evaluate anything, or write files. Adapters for a specific library
are out of scope (GEN2_ARCHITECTURE §8).
"""

from aidatasetkit.interop.alignment import (
    ALIGNED_FOLDS_SCHEMA,
    SAMPLE_ALIGNMENT_SCHEMA,
    SPLIT_CONSISTENCY_SCHEMA,
    AlignedFolds,
    SampleAlignment,
    SplitConsistencyReport,
    align_samples,
    check_split_consistency,
    split_by_sample,
)
from aidatasetkit.interop.protocols import (
    MODALITIES,
    ArrayBatch,
    DatasetRef,
    DatasetReference,
    TensorBatch,
    check_dataset_reference,
    check_sample_ids,
    check_tensor_batch,
)
from aidatasetkit.interop.records import (
    DTYPES,
    RECORDS_FRAME_SCHEMA,
    RECORDS_SCHEMA_SCHEMA,
    ROLES,
    SINGLE_ROLES,
    SUPPORTED_SCHEMA_MAJOR,
    FeatureFamily,
    RecordsColumn,
    RecordsFrame,
    RecordsSchema,
    load_records,
    read_records_schema,
)

__all__ = [
    "ALIGNED_FOLDS_SCHEMA",
    "DTYPES",
    "MODALITIES",
    "RECORDS_FRAME_SCHEMA",
    "RECORDS_SCHEMA_SCHEMA",
    "ROLES",
    "SAMPLE_ALIGNMENT_SCHEMA",
    "SINGLE_ROLES",
    "SPLIT_CONSISTENCY_SCHEMA",
    "SUPPORTED_SCHEMA_MAJOR",
    "AlignedFolds",
    "ArrayBatch",
    "DatasetRef",
    "DatasetReference",
    "FeatureFamily",
    "RecordsColumn",
    "RecordsFrame",
    "RecordsSchema",
    "SampleAlignment",
    "SplitConsistencyReport",
    "TensorBatch",
    "align_samples",
    "check_dataset_reference",
    "check_sample_ids",
    "check_split_consistency",
    "check_tensor_batch",
    "load_records",
    "read_records_schema",
    "split_by_sample",
]
