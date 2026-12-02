"""Interchangeable song classifiers.

- ``rule_based``: genre taxonomy + release year, fully offline and instant.
- ``local_embeddings``: semantic similarity with a multilingual model run locally.
- ``llm_cloud``: Gemini or OpenAI, for users who configure an API key.

All of them implement ``base.BaseClassifier``. Pure logic: no Streamlit, no print/input.
This module stays import-light on purpose (``llm_cloud`` imports ``ai``, which imports
``classifiers.base``), so import the concrete classifiers from their own modules.
"""
