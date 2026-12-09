"""Model adapters. This package is imported INSIDE isolated worker environments.

Rules for adapter code:
  * Import only the Python standard library at module top level; import
    heavy/model-specific libraries lazily inside methods, so one adapter
    module can be shared by several environments.
  * Never fabricate outputs: if a model cannot run, raise AdapterError.
"""
