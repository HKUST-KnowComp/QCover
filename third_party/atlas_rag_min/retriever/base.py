# Vendored into qcover from REAfiner @ 34cae16: code/AutoSchemaKG/atlas_rag/retriever/base.py
# AutoSchemaKG, MIT License, Copyright (c) 2025 HKUST-KnowComp -- see LICENSE.
# Only change: `atlas_rag.` imports -> `atlas_rag_min.`. Do not edit by hand;
# regenerate with third_party/vendor_atlas_rag.py.
from abc import ABC, abstractmethod
from typing import List, Tuple

class BaseRetriever(ABC):
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)
    @abstractmethod
    def retrieve(self, query, topk=5, **kwargs) -> Tuple[List[str], List[str]]:
        raise NotImplementedError("This method should be overridden by subclasses.") 

class BaseEdgeRetriever(BaseRetriever):
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)
    @abstractmethod
    def retrieve(self, query, topk=5, **kwargs) -> Tuple[List[str], List[str]]:
        raise NotImplementedError("This method should be overridden by subclasses.")

class BasePassageRetriever(BaseRetriever):
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)
    @abstractmethod
    def retrieve(self, query, topk=5, **kwargs) -> Tuple[List[str], List[str]]:
        raise NotImplementedError("This method should be overridden by subclasses.")

